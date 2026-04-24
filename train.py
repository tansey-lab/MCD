import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from models import model_nd
from utils import DatasetFromArray, one_hot_encode
from loss import EDMLoss
import numpy as np
import dnnlib
from training_loop import training_loop
from torch_utils import distributed as dist
import os
import torch

# Argument parser
parser = argparse.ArgumentParser(description='Train MCD Model')
parser.add_argument('--exp', type=str, default='BraSyn', help='Experiment name')
parser.add_argument('--data_path', type=str, default='data_path', help='Data path')
parser.add_argument('--mode', type=str, default='attention_injection', help='Imputation mode')
parser.add_argument('--res', type=int, default=48, help='Original resolution')
parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
parser.add_argument('--n_feature', type=int, default=64, help='Latent dim')
parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
parser.add_argument('--total_kimg', type=int, default=2000, help='Total kimg')
parser.add_argument('--kimg_per_tick', type=int, default=1, help='kimg per tick')
parser.add_argument('--snapshot_ticks', type=int, default=500, help='Snapshot ticks')
parser.add_argument('--device', type=int, default=0, help='cuda id')
parser.add_argument('--trial', type=str, default='trail_1', help='trail')
parser.add_argument('--mask_prob', type=float, default=0.9, help='random channel mask prob')
parser.add_argument('--P_mean', type=float, default=0.0, help='P_mean')
parser.add_argument('--ch_mult', type=int, nargs='+', default=1, help='channel multiplier')
parser.add_argument('--attn_res', type=int, nargs='+', default=48, help='attn resolution')
parser.add_argument('--resume', type=str, default=None, help='attn resolution')
parser.add_argument('--resume_state', type=str, default=None, help='attn resolution')

args = parser.parse_args()
device = torch.device('cuda:{}'.format(args.device))
# device = 'mps'
snapshot_dir = os.path.join('snapshots', args.exp)
os.makedirs(snapshot_dir, exist_ok=True)
snapshot_dir = os.path.join(snapshot_dir, 'model_{}'.format(args.mode))
os.makedirs(snapshot_dir, exist_ok=True)

# 'data/BraST_samples_minmax_medvae_full.npy'
data = np.load(args.data_path).astype(np.float32)
target_idx = np.arange(data.shape[1])

dataset_kwargs = dnnlib.EasyDict(
        class_name='utils.DatasetFromArray_N',
        signal=data,
        annotations=np.zeros(data.shape[0]),
        cond=target_idx
    )

data_loader_kwargs = dnnlib.EasyDict(batch_size=args.batch_size)
network_kwargs = dnnlib.EasyDict(
        class_name='network.EDMPrecond',
        model_type='model_nd',
        mode=args.mode,
        cond_channels=data.shape[1],
        model_channels=args.n_feature,
        channel_mult=args.ch_mult,
        num_blocks=2,
        attn_resolutions=args.attn_res,
        dropout=0.1,
        embedding_type='positional',
        resample_filter=[1, 1],
    )

loss_kwargs = dnnlib.EasyDict(class_name='loss.EDMLoss', P_mean=args.P_mean, P_std=1, sigma_data=0.5)
optimizer_kwargs = dnnlib.EasyDict(class_name='torch.optim.Adam', lr=args.lr, betas=[0.9,0.999], eps=1e-8)

training_loop(
        res=args.res,
        run_dir=snapshot_dir, 
        dataset_kwargs=dataset_kwargs,
        data_loader_kwargs=data_loader_kwargs,
        network_kwargs=network_kwargs,
        loss_kwargs=loss_kwargs,
        optimizer_kwargs=optimizer_kwargs,
        batch_size=args.batch_size,
        total_kimg=args.total_kimg,
        kimg_per_tick=args.kimg_per_tick,
        snapshot_ticks=args.snapshot_ticks,
        exp_name='model_{}_{}'.format(args.trial, args.n_feature),
        resume_pkl=args.resume,
        resume_state_dump=args.resume_state,
        device=device,
        mask_prob=args.mask_prob
    )
