import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_loaders(root, batch_size, num_workers):
    tfm = transforms.Compose([transforms.ToTensor()])
    train = datasets.MNIST(root, train=True, download=True, transform=tfm)
    test  = datasets.MNIST(root, train=False, download=True, transform=tfm)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True),
        DataLoader(test,  batch_size=batch_size, shuffle=False, num_workers=num_workers)
    )
