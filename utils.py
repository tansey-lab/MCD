import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

class DatasetFromArray(Dataset):
    def __init__(self, signal, annotations=None, cond=None):
        self.annotations = annotations
        self.signal = signal
        # self.cond = raw
        self.select = torch.ones(signal.shape[1], dtype=torch.bool)
        self.select[cond] = False
        self.resolution = signal.shape[-1]
        self.num_channels = 1
        self.label_dim = annotations.shape[-1]
        
    def __len__(self):
        return self.signal.shape[0]

    def __getitem__(self, idx):
        signal = self.signal[idx][~self.select]
        label = self.signal[idx][self.select]
        return signal, label

class DatasetFromArray_N(Dataset):
    def __init__(self, signal, annotations=None, cond=None):
        self.annotations = annotations
        self.signal = signal
        self.select = torch.zeros(signal.shape[1], dtype=torch.bool)
        self.select[cond] = True
        self.resolution = signal.shape[-1]
        self.num_channels = 1
        self.label_dim = annotations.shape[-1]
        
    def __len__(self):
        return self.signal.shape[0]

    def __getitem__(self, idx):
        signal = self.signal[idx][self.select]
        label = self.signal[idx][self.select]
        return signal, label

def to_one_hot(c, num_classes):
    return nn.functional.one_hot(c, num_classes=num_classes).float()

def one_hot_encode(label, num_classes=10):
    one_hot = torch.zeros(num_classes)
    one_hot[label] = 1
    return one_hot