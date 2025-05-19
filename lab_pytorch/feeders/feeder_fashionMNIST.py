import os
import math
import numpy as np
import pandas as pd
from mpi4py import MPI
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data.distributed import DistributedSampler

class fashionMNISTDataset(Dataset):
    def __init__(self, df, transform=None, target_transform=None):
        self.df = df
        self.labels = df.pop('label').astype(int)
        self.pixels = df.to_numpy(dtype=np.uint8)
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        image = self.pixels[idx].reshape(28, 28)
        label = self.labels.iloc[idx]

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        
        return image, label

class fashionMNIST:
    def __init__(self, batch_size):
        self.comm = MPI.COMM_WORLD
        self.size = self.comm.Get_size()
        self.rank = self.comm.Get_rank()
        self.train_df = pd.read_csv("./data/fashion-mnist_train.csv")
        self.valid_df = pd.read_csv("./data/fashion-mnist_test.csv")
        self.batch_size = batch_size
        self.local_batch_size = batch_size // self.size
        self.num_train_samples = len(self.train_df)
        self.num_valid_samples = len(self.valid_df)

        if self.rank == 0:
            train_partitions = self.make_partition(self.num_train_samples)
            valid_partitions = self.make_partition(self.num_valid_samples)
        else:
            train_partitions = None
            valid_partitions = None

        train_partitions = self.comm.bcast(train_partitions, root=0)
        valid_partitions = self.comm.bcast(valid_partitions, root=0)

        self.training_data = fashionMNISTDataset(
            df=self.train_df.iloc[train_partitions[self.rank]],
            transform=ToTensor()
        )
        self.validation_data = fashionMNISTDataset(
            df=self.valid_df.iloc[valid_partitions[self.rank]],
            transform=ToTensor()
        )
        
    def shuffle_train_dataset(self):
        train_partitions = {}

        if self.rank == 0:
            train_partitions = self.make_partition(self.num_train_samples)
        else:
            train_partitions = None

        train_partitions = self.comm.bcast(train_partitions, root=0)

        self.training_data = fashionMNISTDataset(
            df=self.train_df.iloc[train_partitions[self.rank]],
            transform=ToTensor()
        )

    def shuffle_valid_dataset(self):
        valid_partitions = {}

        if self.rank == 0:
            valid_partitions = self.make_partition(self.num_train_samples)
        else:
            valid_partitions = None

        valid_partitions = self.comm.bcast(valid_partitions, root=0)

        self.validation_data = fashionMNISTDataset(
            df=self.valid_df.iloc[valid_partitions[self.rank]],
            transform=ToTensor()
        )

    def make_partition(self, num_samples):
        partitions = {}
        indices = np.arange(0, num_samples)
        num_partition = num_samples // self.size
    
        np.random.shuffle(indices)
        for rank, i in enumerate(range(0, num_samples, num_partition)):
            partition = indices[i:i + num_partition]
            partitions[rank] = partition
        
        return partitions

    def train_dataset(self):
        training_loader = DataLoader(
            self.training_data,
            batch_size = self.local_batch_size,
            shuffle = False,
            drop_last = False,
        )
        return training_loader
    
    def valid_dataset(self):
        validation_loader = DataLoader(
            self.validation_data,
            batch_size = self.local_batch_size,
            shuffle = False,
            drop_last = False,
        )
        return validation_loader
    