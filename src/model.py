import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvEnergy(nn.Module):
    """
    E_theta(x): R^{1x28x28} -> R (скаляр энергии)
    """
    def __init__(self, c=64, clamp_energy=1.0, scale=10.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, c, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c, 3, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True),  
            nn.Conv2d(c, 2*c, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(2*c, 2*c, 3, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True), 
            nn.Conv2d(2*c, 4*c, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(4*c, 1)
        self.clamp_energy = clamp_energy
        self.scale = scale

    def forward(self, x):
        h = self.net(x)     
        h = h.flatten(1)
        e = self.head(h)           
        if self.clamp_energy is not None:
            e = torch.tanh(e / self.scale) * (self.clamp_energy * self.scale)
        return e.squeeze(1)
