'''
Large-scale Machine Learning Systems Lab. (LMLS lab)
2025/05/22
Seungjun Lee, Undergraduate Researcher, Inha University.
<12202623@inha.edu>
'''
import torch
from torch import nn
import torch.distributed as dist
import config as cfg
from train import framework
from mpi4py import MPI
from solvers.sgd import SGD
from model import NeuralNetwork
from feeders.feeder_fashionMNIST import fashionMNIST

if __name__ == '__main__':
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    num_gpus = torch.cuda.device_count()
    local_rank = rank % num_gpus

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    
    # datasets
    if cfg.dataset == "fashionMNIST":
        batch_size = cfg.fashionMNIST_config["batch_size"]
        num_epochs = cfg.fashionMNIST_config["epochs"]
        learning_rate = cfg.fashionMNIST_config["learning_rate"]
        num_classes = cfg.fashionMNIST_config["num_classes"]

        dataset = fashionMNIST(batch_size = batch_size)
    else:
        print("config.py has a wrong dataset definition.\n")
        exit()
    
    # models
    if cfg.model == "NeuralNetwork":
        model = NeuralNetwork().to(device)
    else:
        print("Invalid model option!\n")
        exit()

    # optimizers
    if cfg.optimizer == 0:
        solver = SGD(model = model,
                     learning_rate = learning_rate,
                     num_classes = num_classes,
                     device = device,)
    else:
        print("Invalid optimizer option!\n")
        exit()

    if rank == 0:
        print("\n============ Trainer Configuration ============")
        print(f"{'Feeder':<20}: {cfg.dataset}")
        print(f"{'Model':<20}: {cfg.model}")
        print(f"{'Learning rate':<20}: {learning_rate}")
        print(f"{'Batch size':<20}: {batch_size}")
        print(f"{'Epochs':<20}: {num_epochs}")
        print("===============================================\n")

    # trainer
    trainer = framework(model = model,
                        dataset = dataset,
                        solver = solver,
                        num_epochs = num_epochs,
                        learning_rate = learning_rate,
                        num_classes = num_classes,
                        device = device,)
    trainer.train()
