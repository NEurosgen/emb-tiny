import torch

def sgld_sample(x0, energy_fn, steps, step_size, noise_std):
    x = x0.clone().detach().requires_grad_(True)
    for _ in range(steps):
        e = energy_fn(x).sum()
        grad = torch.autograd.grad(e, x, create_graph=False)[0]
        x = x + step_size * grad + noise_std * torch.randn_like(x)
        x = x.clamp(0.0, 1.0).detach().requires_grad_(True)
    return x.detach()
