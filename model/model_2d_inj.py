import numpy as np
import torch
from torch_utils import persistence
from torch.nn.functional import silu, one_hot
import torch.nn as nn
from .model_backbone import weight_init, Linear, GroupNorm, AttentionOp, PositionalEmbedding, FourierEmbedding
import math

def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


@persistence.persistent_class
class Conv2d(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel, bias=True, up=False, down=False,
                 resample_filter=[1, 1], fused_resample=False, init_mode='kaiming_normal', 
                 init_weight=1, init_bias=0,):
        assert not (up and down)
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.up = up
        self.down = down
        self.fused_resample = fused_resample

        init_kwargs = dict(mode=init_mode, fan_in=in_channels*kernel*kernel, fan_out=out_channels*kernel*kernel)
        self.weight = torch.nn.Parameter(weight_init([out_channels, in_channels, kernel, kernel], **init_kwargs) * init_weight) if kernel else None
        self.bias = torch.nn.Parameter(weight_init([out_channels], **init_kwargs) * init_bias) if kernel and bias else None
        
        f = torch.as_tensor(resample_filter, dtype=torch.float32)
        f = f.ger(f).unsqueeze(0).unsqueeze(1) / f.sum().square()
        self.register_buffer('resample_filter', f if up or down else None)

    def forward(self, x):
        w = self.weight.to(x.dtype) if self.weight is not None else None
        b = self.bias.to(x.dtype) if self.bias is not None else None
        f = self.resample_filter.to(x.dtype) if self.resample_filter is not None else None
        w_pad = w.shape[-1] // 2 if w is not None else 0
        f_pad = (f.shape[-1] - 1) // 2 if f is not None else 0

        if self.fused_resample and self.up and w is not None:
            x = torch.nn.functional.conv_transpose2d(x, f.mul(4).tile([self.in_channels, 1, 1, 1]), groups=self.in_channels, stride=2, padding=max(f_pad - w_pad, 0))
            x = torch.nn.functional.conv2d(x, w, padding=max(w_pad - f_pad, 0))
        elif self.fused_resample and self.down and w is not None:
            x = torch.nn.functional.conv2d(x, w, padding=w_pad+f_pad)
            x = torch.nn.functional.conv2d(x, f.tile([self.out_channels, 1, 1, 1]), groups=self.out_channels, stride=2)
        else:
            if self.up:
                x = torch.nn.functional.conv_transpose2d(x, f.mul(4).tile([self.in_channels, 1, 1, 1]), groups=self.in_channels, stride=2, padding=f_pad)
            if self.down:
                x = torch.nn.functional.conv2d(x, f.tile([self.in_channels, 1, 1, 1]), groups=self.in_channels, stride=2, padding=f_pad)
            if w is not None:
                x = torch.nn.functional.conv2d(x, w, padding=w_pad)
        if b is not None:
            x = x.add_(b.reshape(1, -1, 1, 1))
        return x


class GlobalChannelAttention(nn.Module):
    """ Squeeze-and-Excitation (SE) block for global-channel attention. """
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # Global pooling: (B, C, H, W) → (B, C, 1, 1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()  # Outputs per-channel attention weights
        )

    def forward(self, x):
        B, C, H, W = x.shape
        avg_out = self.global_avg_pool(x).view(B, C)  # Compute per-channel global statistics
        attn_weights = self.fc(avg_out).view(B, C, 1, 1)  # Get per-channel attention weights
        return x * attn_weights  # Scale the feature map accordingly

def init_xavier(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def init_zeros(m):
    if isinstance(m, nn.Linear):
        nn.init.zeros_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

@persistence.persistent_class
class UNetBlock(torch.nn.Module):
    def __init__(self,
        res, in_channels, out_channels, emb_channels, up=False, down=False, attention=False,
        num_heads=None, channels_per_head=64, dropout=0, skip_scale=1, eps=1e-5,
        resample_filter=[1,1], resample_proj=False, adaptive_scale=True,
        init=dict(), init_zero=dict(init_weight=0), init_attn=None,
    ):
        super().__init__()
        self.res = res
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.emb_channels = emb_channels
        self.num_heads = 0 if not attention else num_heads if num_heads is not None else out_channels // channels_per_head
        self.dropout = dropout
        self.skip_scale = skip_scale
        self.adaptive_scale = adaptive_scale

        self.norm0 = GroupNorm(num_channels=in_channels, eps=eps)
        self.conv0 = Conv2d(in_channels=in_channels, out_channels=out_channels, kernel=3, up=up, down=down, resample_filter=resample_filter, **init) #kernel size
        self.affine = Linear(in_features=emb_channels, out_features=out_channels*(2 if adaptive_scale else 1), **init)
        self.norm1 = GroupNorm(num_channels=out_channels, eps=eps)
        self.conv1 = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=3, **init_zero) #kernel size

        self.skip = None
        if out_channels != in_channels or up or down:
            kernel = 1 if resample_proj or out_channels!= in_channels else 0
            self.skip = Conv2d(in_channels=in_channels, out_channels=out_channels, kernel=kernel, up=up, down=down, resample_filter=resample_filter, **init)

        if self.num_heads:
            self.norm2 = GroupNorm(num_channels=out_channels, eps=eps)
            self.qkv = Conv2d(in_channels=out_channels, out_channels=out_channels*3, kernel=1, **(init_attn if init_attn is not None else init))
            self.proj = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=1, **init_zero)

        self.channel_attn = ChannelSelfAttention(token_size=self.res**2, max_seq_len=out_channels, d_model=96, num_heads=3)

    def forward(self, x, emb):
        orig = x
        x = self.conv0(silu(self.norm0(x)))

        params = self.affine(emb).unsqueeze(2).unsqueeze(3).to(x.dtype)
        # print(x.shape, params.shape)
        if self.adaptive_scale:
            scale, shift = params.chunk(chunks=2, dim=1)
            x = silu(torch.addcmul(shift, self.norm1(x), scale + 1))
        else:
            x = silu(self.norm1(x.add_(params)))

        x = self.conv1(torch.nn.functional.dropout(x, p=self.dropout, training=self.training))

        x = x.add_(self.skip(orig) if self.skip is not None else orig)
        x = x * self.skip_scale
        
        if self.num_heads:
            q, k, v = self.qkv(self.norm2(x)).reshape(x.shape[0] * self.num_heads, x.shape[1] // self.num_heads, 3, -1).unbind(2)
            w = AttentionOp.apply(q, k)
            a = torch.einsum('nqk,nck->ncq', w, v)
            x = self.proj(a.reshape(*x.shape)).add_(x)
            x = x * self.skip_scale
        x = self.channel_attn(x)
        return x

class ChannelSelfAttention(nn.Module):
    def __init__(self, token_size, max_seq_len, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads

        # Token embeddings
        self.token_embedding = nn.Linear(token_size, d_model)

        # Sinusoidal positional embeddings (fixed, not learnable)
        self.register_buffer('positional_embedding', self._create_positional_embedding(max_seq_len, d_model))

        # Self-attention layers
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        # Output projection
        self.out_proj = nn.Linear(d_model, token_size)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Layer norm
        self.layer_norm = nn.LayerNorm(d_model)

    def _create_positional_embedding(self, max_seq_len, d_model):
        """Create sinusoidal positional embeddings"""
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()

        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)  # Even positions
        pe[:, 1::2] = torch.cos(position * div_term)  # Odd positions

        return pe.unsqueeze(0)  # (1, max_seq_len, d_model)

    def forward(self, input_ids, attention_mask=None):
        """
        Args:
            input_ids: (batch_size, seq_len) - token IDs
            attention_mask: (batch_size, seq_len) - 1 for real tokens, 0 for padding
        Returns:
            output: (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, H, W = input_ids.shape

        # Token embeddings
        token_emb = self.token_embedding(input_ids.reshape(batch_size, seq_len, -1))  # (batch_size, seq_len, d_model)

        # Sinusoidal positional embeddings
        pos_emb = self.positional_embedding[:, :seq_len, :]  # (1, seq_len, d_model)

        # Add token + positional embeddings
        x = token_emb + pos_emb  # (batch_size, seq_len, d_model)

        # Layer norm (pre-norm)
        x_norm = self.layer_norm(x)

        # Linear projections for Q, K, V
        Q = self.query(x_norm)  # (batch_size, seq_len, d_model)
        K = self.key(x_norm)    # (batch_size, seq_len, d_model)
        V = self.value(x_norm)  # (batch_size, seq_len, d_model)

        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len, d_k)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len, d_k)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)  # (batch_size, num_heads, seq_len, d_k)

        # attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (batch_size, num_heads, seq_len, seq_len)

        # attention mask
        if attention_mask is not None:
            # Convert mask to attention mask (0 for padding, -inf for blocked positions)
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)  # (batch_size, 1, 1, seq_len)
            attention_mask = (1.0 - attention_mask) * -10000.0
            scores = scores + attention_mask

        # softmax
        attention_weights = torch.softmax(scores, dim=-1)  # (batch_size, num_heads, seq_len, seq_len)
        attention_weights = self.dropout(attention_weights)

        # attention to values
        context = torch.matmul(attention_weights, V)  # (batch_size, num_heads, seq_len, d_k)

        # concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)  # (batch_size, seq_len, d_model)

        # output projection
        output = self.out_proj(context)  # (batch_size, seq_len, d_model)
        output = self.dropout(output)

        # residual connection
        output = output.reshape(batch_size, seq_len, H, W) + input_ids  # (batch_size, seq_len, d_model)
        return output

#----------------------------------------------------------------------------
# Baed on the EDM implemenation of the DDPM++ and NCSN++ architectures
@persistence.persistent_class
class UNet_2d_inj(torch.nn.Module):
    def __init__(self,
        img_resolution,                     # Image resolution at input/output.
        in_channels,                        # Number of color channels at input.
        out_channels,                       # Number of color channels at output.
        cond_channels,
        label_dim           = 0,            # Number of class labels, 0 = unconditional.
        augment_dim         = 0,            # Augmentation label dimensionality, 0 = no augmentation.

        model_channels      = 128,          # Base multiplier for the number of channels.
        channel_mult        = [1,2,2,2],    # Per-resolution multipliers for the number of channels.
        channel_mult_emb    = 4,            # Multiplier for the dimensionality of the embedding vector.
        num_blocks          = 4,            # Number of residual blocks per resolution.
        attn_resolutions    = [16],         # List of resolutions with self-attention.
        dropout             = 0.10,         # Dropout probability of intermediate activations.
        label_dropout       = 0,            # Dropout probability of class labels for classifier-free guidance.

        embedding_type      = 'positional', # Timestep embedding type: 'positional' for DDPM++, 'fourier' for NCSN++.
        channel_mult_noise  = 1,            # Timestep embedding size: 1 for DDPM++, 2 for NCSN++.
        encoder_type        = 'standard',   # Encoder architecture: 'standard' for DDPM++, 'residual' for NCSN++.
        decoder_type        = 'standard',   # Decoder architecture: 'standard' for both DDPM++ and NCSN++.
        resample_filter     = [1,1],        # Resampling filter: [1,1] for DDPM++, [1,3,3,1] for NCSN++.
    ):
        assert embedding_type in ['fourier', 'positional']
        assert encoder_type in ['standard', 'skip', 'residual']
        assert decoder_type in ['standard', 'skip']

        super().__init__()
        self.label_dropout = label_dropout
        emb_channels = model_channels * channel_mult_emb
        noise_channels = model_channels * channel_mult_noise
        init = dict(init_mode='xavier_uniform')
        init_zero = dict(init_mode='xavier_uniform', init_weight=1e-5)
        init_attn = dict(init_mode='xavier_uniform', init_weight=np.sqrt(0.2))
        block_kwargs = dict(
            emb_channels=emb_channels, num_heads=1, dropout=dropout, skip_scale=np.sqrt(0.5), eps=1e-6,
            resample_filter=resample_filter, resample_proj=True, adaptive_scale=False,
            init=init, init_zero=init_zero, init_attn=init_attn,
        )

        self.input_hint_block = nn.Sequential(
            nn.Conv2d(cond_channels, 96, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(96, 128, 3, padding=1),
            nn.SiLU(),
            zero_module(nn.Conv2d(128, model_channels, 3, padding=1))
        )

        # Mapping.
        self.map_noise = PositionalEmbedding(num_channels=noise_channels, endpoint=True) if embedding_type == 'positional' else FourierEmbedding(num_channels=noise_channels)
        self.map_label = Linear(in_features=label_dim, out_features=noise_channels, **init) if label_dim else None
        self.map_augment = Linear(in_features=augment_dim, out_features=noise_channels, bias=False, **init) if augment_dim else None
        self.map_layer0 = Linear(in_features=noise_channels, out_features=emb_channels, **init)
        self.map_layer1 = Linear(in_features=emb_channels, out_features=emb_channels, **init)

        # Encoder.
        self.enc = torch.nn.ModuleDict()
        self.cond = torch.nn.ModuleDict()
        self.zero_conv = torch.nn.ModuleDict()
        cout = in_channels
        caux = in_channels
        for level, mult in enumerate(channel_mult):
            res = img_resolution >> level
            if level == 0:
                cin = cout
                cout = model_channels
                self.enc[f'{res}x{res}_conv'] = Conv2d(in_channels=cin, out_channels=cout, kernel=3, **init) #kernel size
                self.cond[f'{res}x{res}_conv'] = Conv2d(in_channels=cin, out_channels=cout, kernel=3, **init) #kernel size
                self.zero_conv[f'{res}x{res}_conv'] = zero_module(nn.Conv2d(cout, cout, 1, padding=0))
            else:
                self.enc[f'{res}x{res}_down'] = UNetBlock(res=res, in_channels=cout, out_channels=cout, down=True, **block_kwargs)
                self.cond[f'{res}x{res}_down'] = UNetBlock(res=res, in_channels=cout, out_channels=cout, down=True, **block_kwargs)
                self.zero_conv[f'{res}x{res}_down'] = zero_module(nn.Conv2d(cout, cout, 1, padding=0))
                if encoder_type == 'skip':
                    self.enc[f'{res}x{res}_aux_down'] = Conv2d(in_channels=caux, out_channels=caux, kernel=0, down=True, resample_filter=resample_filter)
                    self.enc[f'{res}x{res}_aux_skip'] = Conv2d(in_channels=caux, out_channels=cout, kernel=1, **init)
                    self.cond[f'{res}x{res}_aux_down'] = Conv2d(in_channels=caux, out_channels=caux, kernel=0, down=True, resample_filter=resample_filter)
                    self.zero_conv[f'{res}x{res}_aux_down'] = zero_module(nn.Conv2d(caux, caux, 1, padding=0))
                    self.cond[f'{res}x{res}_aux_skip'] = Conv2d(in_channels=caux, out_channels=cout, kernel=1, **init)
                    self.zero_conv[f'{res}x{res}_aux_skip'] = zero_module(nn.Conv2d(cout, cout, 1, padding=0))
                if encoder_type == 'residual':
                    self.enc[f'{res}x{res}_aux_residual'] = Conv2d(in_channels=caux, out_channels=cout, kernel=3, down=True, resample_filter=resample_filter, fused_resample=True, **init) #kernel size
                    self.cond[f'{res}x{res}_aux_residual'] = Conv2d(in_channels=caux, out_channels=cout, kernel=3, down=True, resample_filter=resample_filter, fused_resample=True, **init)
                    self.zero_conv[f'{res}x{res}_aux_residual'] = zero_module(nn.Conv2d(cout, cout, 1, padding=0))
                    caux = cout
            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                attn = (res in attn_resolutions)
                self.enc[f'{res}x{res}_block{idx}'] = UNetBlock(res=res, in_channels=cin, out_channels=cout, attention=attn, **block_kwargs)
                self.cond[f'{res}x{res}_block{idx}'] = UNetBlock(res=res, in_channels=cin, out_channels=cout, attention=attn, **block_kwargs)
                self.zero_conv[f'{res}x{res}_block{idx}'] = zero_module(nn.Conv2d(cout, cout, 1, padding=0))
        skips = [block.out_channels for name, block in self.enc.items() if 'aux' not in name]

        # Decoder.
        self.dec = torch.nn.ModuleDict()
        self.inject = torch.nn.ModuleDict()
        self.middle = torch.nn.ModuleDict()
        # self.middle_out
        for level, mult in reversed(list(enumerate(channel_mult))):
            res = img_resolution >> level
            if level == len(channel_mult) - 1:
                self.dec[f'{res}x{res}_in0'] = UNetBlock(res=res, in_channels=cout, out_channels=cout, attention=True, **block_kwargs)
                self.dec[f'{res}x{res}_in1'] = UNetBlock(res=res, in_channels=cout, out_channels=cout, **block_kwargs)
                self.inject[f'{res}x{res}_in1'] = GlobalChannelAttention(cout)
                self.middle[f'{res}x{res}_in0'] = UNetBlock(res=res, in_channels=cout, out_channels=cout, attention=True, **block_kwargs)
                self.middle[f'{res}x{res}_in1'] = UNetBlock(res=res, in_channels=cout, out_channels=cout, **block_kwargs)
                self.middle_out = zero_module(nn.Conv2d(cout, cout, 1, padding=0))
            else:
                self.dec[f'{res}x{res}_up'] = UNetBlock(res=res, in_channels=cout, out_channels=cout, up=True, **block_kwargs)
            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                attn = (idx == num_blocks and res in attn_resolutions)
                self.dec[f'{res}x{res}_block{idx}'] = UNetBlock(res=res, in_channels=cin, out_channels=cout, attention=attn, **block_kwargs)
                if idx < 2:
                    self.inject[f'{res}x{res}_block{idx}'] = GlobalChannelAttention(cout)
                else:
                    if level > 0:
                        cin_inj = model_channels * channel_mult[level-1]
                    else:
                        cin_inj = cout
                    self.inject[f'{res}x{res}_block{idx}'] = GlobalChannelAttention(cin_inj)
            if decoder_type == 'skip' or level == 0:
                if decoder_type == 'skip' and level < len(channel_mult) - 1:
                    self.dec[f'{res}x{res}_aux_up'] = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=0, up=True, resample_filter=resample_filter)
                self.dec[f'{res}x{res}_aux_norm'] = GroupNorm(num_channels=cout, eps=1e-6)
                self.dec[f'{res}x{res}_aux_conv'] = Conv2d(in_channels=cout, out_channels=out_channels, kernel=3, **init_zero) #kernel size
        print('out res', res)
        # self.out_ch_attn = CrossChannelAttention(res**2, norm_ch=out_channels, num_groups=5)
        self.out_ch_attn = GlobalChannelAttention(out_channels, reduction=4)
        self.out_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        # Initialize weights to identity
        with torch.no_grad():
            self.out_conv.weight.zero_()
            for i in range(out_channels):
                self.out_conv.weight[i, i, 0, 0] = 1.0  # Set diagonal elements to 1
            self.out_conv.bias.zero_()

        print('out_ch_attn {}'.format(out_channels))

    def channel_mask(self, hint, p):
        B, C = hint.shape[:2]
        if p == 1:
            # randomly choose 1 channel
            indices = torch.randint(0, C, (B,))
            mask = 1-one_hot(indices, num_classes=C).float().to(hint.device)
        else:
            # 1 with probability p, 0 with probability 1 - p
            mask = torch.bernoulli(torch.full((B, C), p, device=hint.device))
        return mask[:, :, None, None]

    def forward(self, x, noise_labels, class_labels, hint, p=0.9, augment_labels=None):
        # Mapping.s
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape) # swap sin/cos
        if self.map_label is not None:
            tmp = class_labels
            if self.training and self.label_dropout:
                tmp = tmp * (torch.rand([x.shape[0], 1], device=x.device) >= self.label_dropout).to(tmp.dtype)
            emb = emb + self.map_label(tmp * np.sqrt(self.map_label.in_features))
        if self.map_augment is not None and augment_labels is not None:
            emb = emb + self.map_augment(augment_labels)
        emb = silu(self.map_layer0(emb))
        emb = silu(self.map_layer1(emb))
        mask = self.channel_mask(hint, p)
        guided_hint = self.input_hint_block(hint * mask.reshape(hint.shape[0], hint.shape[1], 1, 1))

        # Encoder.
        skips = []
        img_cond = []
        aux = x
        for (name, block), (_, block_cond), (_, block_zc) in zip(self.enc.items(), self.cond.items(), self.zero_conv.items()):
            if 'aux_down' in name:
                aux = block(aux)
            elif 'aux_skip' in name:
                x = skips[-1] = x + block(aux)
            elif 'aux_residual' in name:
                x = skips[-1] = aux = (x + block(aux)) / np.sqrt(2)
            else:
                if guided_hint is not None:
                    c_img = block_cond(x, emb) if isinstance(block, UNetBlock) else block_cond(x)
                    # print(c_img.shape)
                    # print(guided_hint.shape)
                    c_img += guided_hint
                    guided_hint = None
                else:
                    c_img = block_cond(c_img, emb) if isinstance(block, UNetBlock) else block_cond(c_img)
                img_cond.append(block_zc(c_img))

                x = block(x, emb) if isinstance(block, UNetBlock) else block(x)
                skips.append(x)

        for name, block in self.middle.items():
            c_img = block(c_img, emb)
        img_cond.append(self.middle_out(c_img))

        # Decoder.

        aux = None
        tmp = None
        for name, block in self.dec.items():
            if 'aux_up' in name:
                aux = block(aux)
            elif 'aux_norm' in name:
                tmp = block(x)
            elif 'aux_conv' in name:
                tmp = block(silu(tmp))
                aux = tmp if aux is None else tmp + aux
            else:
                if x.shape[1] != block.in_channels:
                    s = skips.pop()
                    c = img_cond.pop()
                    x = torch.cat([x, s+self.inject[name](c)], dim=1)
                x = block(x, emb)
                if 'in1' in name:
                    x += self.inject[name](img_cond.pop())
        aux_attn = self.out_ch_attn(aux)
        aux = aux + self.out_conv(aux_attn)
        return aux
