from model.model_2d import UNet_2d
from model.model_2d_inj import UNet_2d_inj

def model_nd(
    img_resolution,                     # Image resolution at input/output.
    mode,                               # Number of input dimension, 1 or 2.
    in_channels,                        # Number of channels at input.
    out_channels,                       # Number of channels at output.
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
    **kwargs
    ):
    if mode == 'simple_injection':
        return UNet_2d(img_resolution, in_channels, out_channels, cond_channels, label_dim, augment_dim, model_channels,
                       channel_mult, channel_mult_emb, num_blocks, attn_resolutions, dropout, label_dropout,
                       embedding_type, channel_mult_noise, encoder_type, decoder_type, resample_filter, **kwargs)
    elif mode == 'attention_injection':
        return UNet_2d_inj(img_resolution, in_channels, out_channels, cond_channels, label_dim, augment_dim, model_channels,
                       channel_mult, channel_mult_emb, num_blocks, attn_resolutions, dropout, label_dropout,
                       embedding_type, channel_mult_noise, encoder_type, decoder_type, resample_filter, **kwargs)