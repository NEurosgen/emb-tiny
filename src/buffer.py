import torch
import random

class ReplayBuffer:
    def __init__(self, size, shape, device):
        self.size = size
        self.shape = shape
        self.device = device
        self.storage = torch.rand((size, *shape), device=device)  # [0,1]
        self.ptr = 0
        self.full = False

    def sample(self, n):
        idx = torch.randint(0, self.size if self.full else max(self.ptr, 1), (n,), device=self.device)
        return self.storage[idx].clone()

    def add(self, x):
        b = x.size(0)
        end = self.ptr + b
        if end <= self.size:
            self.storage[self.ptr:end] = x.detach()
        else:
            first = self.size - self.ptr
            self.storage[self.ptr:] = x[:first].detach()
            self.storage[:end % self.size] = x[first:].detach()
            self.full = True
        self.ptr = end % self.size
