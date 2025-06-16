'''
Large-scale Machine Learning Systems Lab. (LMLS lab)
2025/05/22
Seungjun Lee, Undergraduate Researcher, Inha University.
<12202623@inha.edu>
'''
import time
import numpy as np
import torch
from torch import nn
from mpi4py import MPI

class SGD:
    def __init__(self, model, learning_rate, num_classes, device):
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()
        self.num_classes = num_classes
        self.model = model
        self.learning_rate = learning_rate
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(model.parameters(), lr = learning_rate)
        self.device = device

    def train_step(self, model, dataloader):
        data_len = len(dataloader.dataset)
        self.model.train()
        for batch, (data, label) in enumerate(dataloader):
            data, label = data.to(self.device), label.to(self.device)

            pred = self.model(data)
            loss = self.loss_fn(pred, label)

            loss.backward()
            self.average_gradient(model)
            self.optimizer.step()
            self.optimizer.zero_grad()
            if batch % 100 == 0 and self.rank == 0:
                loss, current = loss.item(), (batch + 1) * len(data) * self.size
                print(f"loss: {loss:>7f}  [{current:>5d}/{data_len * self.size:>5d}]")
        
    def valid_step(self, dataloader):
        data_len = len(dataloader.dataset)
        num_batches = len(dataloader)
        test_loss, correct = 0, 0
        self.model.eval()
        with torch.no_grad():
            for data, label in dataloader:
                data, label = data.to(self.device), label.to(self.device)
                pred = self.model(data)
                test_loss += self.loss_fn(pred, label).item()
                correct += (pred.argmax(1) == label).type(torch.float).sum().item()
            test_loss /= num_batches
            correct /= data_len

            test_loss = self.comm.allreduce(test_loss, op=MPI.SUM) / self.size
            correct = self.comm.allreduce(correct, op=MPI.SUM) / self.size

            if self.rank == 0:
                print(f"Valid Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

    def average_gradient(self, model):
        with torch.no_grad():
            for param in model.parameters():
                grad_param = self.comm.allreduce(param.grad.cpu(), op=MPI.SUM) / self.size
                param.grad.copy_(grad_param)
