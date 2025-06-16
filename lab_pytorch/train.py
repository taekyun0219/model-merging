'''
Large-scale Machine Learning Systems Lab. (LMLS lab)
2025/06/16
Seungjun Lee, Undergraduate Researcher, Inha University.
<12202623@inha.edu>
'''
import torch
import time
from torch import nn
from mpi4py import MPI
from torch.nn.utils import parameters_to_vector, vector_to_parameters

class framework:
    def __init__(self, model, dataset, solver, **kargs):
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()
        self.model = model
        self.dataset = dataset
        self.solver = solver    
        self.num_epochs = kargs["num_epochs"]
        self.learning_rate = kargs["learning_rate"]
        self.num_classes = kargs["num_classes"]
        
    def train(self):
        self.broadcast_model()
        train_dataloader = self.dataset.train_dataset()
        start_time = time.time()

        # training loop
        for epoch in range(self.num_epochs):
            if self.rank == 0:
                print(f"Epoch {epoch+1}\n-------------------------------")
            
            self.solver.train_step(self.model, train_dataloader)
            self.evaluate()

            self.dataset.global_shuffle_partition()
            train_dataloader = self.dataset.train_dataset()
        end_time = time.time()
        elapsed = end_time - start_time
        if self.rank == 0:
            print(f"Elapsed training time: {elapsed:.2f}초")

    def evaluate(self):
        valid_dataloader = self.dataset.valid_dataset()
        self.solver.valid_step(valid_dataloader)

    def broadcast_model(self):
        myparam = self.model.state_dict()
        for n, t in myparam.items():
            global_t = self.comm.bcast(t, root = 0)
            myparam[n] = global_t
        self.model.load_state_dict(myparam)
