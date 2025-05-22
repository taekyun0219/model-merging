'''
Large-scale Machine Learning Systems Lab. (LMLS lab)
2025/05/22
Seungjun Lee, Undergraduate Researcher, Inha University.
<12202623@inha.edu>
'''
import os
import math
import numpy as np
import pandas as pd
from mpi4py import MPI
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import ToTensor

class fashionMNIST:
    def __init__(self, batch_size):
        self.comm = MPI.COMM_WORLD
        self.size = self.comm.Get_size()
        self.rank = self.comm.Get_rank()
        self.batch_size = batch_size
        self.local_batch_size = batch_size // self.size
        self.training_data = None
        self.training_sub_data = None
        self.validation_data = None
        self.validation_sub_data = None
        self.train_partitions = None
        self.valid_partitions = None

        self.training_data = datasets.FashionMNIST(
            root="data",
            train=True,
            download=True,
            transform=ToTensor()
        )
        self.validation_data = datasets.FashionMNIST(
            root="data",
            train=False,
            download=True,
            transform=ToTensor()
        )

        if self.rank == 0:
            train_indices = self.make_partition(len(self.training_data))
            valid_indices = self.make_partition(len(self.validation_data))
        else:
            train_indices = valid_indices = None
        
        train_indices = self.comm.bcast(train_indices, root=0)
        valid_indices = self.comm.bcast(valid_indices, root=0)
        
        self.training_sub_data = Subset(self.training_data, train_indices[self.rank])
        self.validation_sub_data = Subset(self.validation_data, valid_indices[self.rank])
        
    def train_dataset(self):
        training_loader = DataLoader(
            self.training_sub_data,
            batch_size=self.local_batch_size,
            shuffle=False,
            drop_last=False
        )
        return training_loader

    def valid_dataset(self):
        validation_loader = DataLoader(
            self.validation_sub_data,
            batch_size=self.local_batch_size,
            shuffle=False,
            drop_last=False
        )
        return validation_loader

    def global_shuffle_partition(self):
        if self.rank == 0:
            train_indices = self.make_partition(len(self.training_data))
        else:
            train_indices = None
        
        train_indices = self.comm.bcast(train_indices, root=0)
        self.training_sub_data = Subset(self.training_data, train_indices[self.rank])

    def make_partition(self, num_samples):
        partitions = {}
        indices = np.arange(0, num_samples)
        num_partition = num_samples // self.size
    
        np.random.shuffle(indices)
        for rank, i in enumerate(range(0, num_samples, num_partition)):
            partition = indices[i:i + num_partition]
            partitions[rank] = partition
        
        return partitions
    
