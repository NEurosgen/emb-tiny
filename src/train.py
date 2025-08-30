import os, math, yaml, torch
from torch import optim
from tqdm import trange
from src.model import ConvEnergy
from src.data import get_loaders
from src.sgld import sgld_sample
from src.buffer import ReplayBuffer

def set_seed(s):
    import random, numpy as np
    random.seed(s); torch.manual_seed(s); np.random.seed(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def main(cfg_path="configs/default.yaml"):
    cfg = yaml.safe_load(open(cfg_path))
    set_seed(cfg["seed"])
    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = get_loaders(**cfg["data"])
    model = ConvEnergy(c=cfg["model"]["channels"],
                       clamp_energy=cfg["model"]["clamp_energy"],
                       scale=cfg["model"]["scale"]).to(device)
    opt = optim.Adam(model.parameters(), lr=float(cfg["opt"]["lr"]), weight_decay=float(cfg["opt"]["weight_decay"]))

    buffer = ReplayBuffer(int(cfg["buffer"]["size"]), (1, cfg["model"]["input_size"], cfg["model"]["input_size"]), device)

    step, total = 0, cfg["train"]["steps"]
    it = iter(train_loader)

    pbar = trange(total, desc="train")
    while step < total:
        try:
            x_real, _ = next(it)
        except StopIteration:
            it = iter(train_loader)
            x_real, _ = next(it)

        x_real = x_real.to(device)

        init = cfg["sgld"]["init"]
        if init == "buffer":
            x0 = buffer.sample(x_real.size(0))
        elif init == "data":
            x0 = x_real[torch.randperm(x_real.size(0))].clone()
        else:
            x0 = torch.rand_like(x_real)

        x_fake = sgld_sample(
            x0=x0,
            energy_fn=lambda z: model(z),
            steps=int(cfg["sgld"]["steps"]),
            step_size=float(cfg["sgld"]["step_size"]),
            noise_std=float(cfg["sgld"]["noise_std"]),
        )

        e_real = model(x_real).mean()
        e_fake = model(x_fake).mean()
        loss = e_real - e_fake

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()

        buffer.add(x_fake)

        step += 1
        if step % cfg["train"]["log_every"] == 0:
            pbar.set_postfix(loss=float(loss.detach().cpu()), e_real=float(e_real), e_fake=float(e_fake))
            pbar.update(cfg["train"]["log_every"])

        if step % cfg["train"]["eval_every"] == 0:
            with torch.no_grad():
                from torchvision import datasets, transforms
                tfm = transforms.ToTensor()
                fmnist = datasets.FashionMNIST(cfg["data"]["root"], train=False, download=True, transform=tfm)
                fm_loader = torch.utils.data.DataLoader(fmnist, batch_size=256, shuffle=False)
                def avg_energy(loader):
                    s, n = 0.0, 0
                    for xb, _ in loader:
                        xb = xb.to(device)
                        s += model(xb).sum().item(); n += xb.size(0)
                    return s/n
                en_test = avg_energy(test_loader)
                en_fash = avg_energy(fm_loader)
                print(f"\n[eval] mean E(MNIST)={en_test:.3f} | mean E(FashionMNIST)={en_fash:.3f}")

        if step % cfg["train"]["save_every"] == 0:
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), f"checkpoints/ebm_step_{step}.pt")

    pbar.close()

if __name__ == "__main__":
    main()
