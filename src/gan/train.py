from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "gan_output"


class Images(Dataset):
    def __init__(self, folder):
        self.files = [p for p in folder.rglob("*")
                      if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        self.tf = transforms.Compose([
            transforms.Resize(64), transforms.CenterCrop(64),
            transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(self.files[i]).convert("RGB"))


def up(i, o, stride=2, pad=1):
    return [nn.ConvTranspose2d(i, o, 4, stride, pad, bias=False),
            nn.BatchNorm2d(o), nn.ReLU(True)]


def down(i, o):
    return [nn.Conv2d(i, o, 4, 2, 1, bias=False),
            nn.BatchNorm2d(o), nn.LeakyReLU(0.2, True)]


def init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


G = nn.Sequential(
    *up(100, 512, 1, 0), *up(512, 256), *up(256, 128), *up(128, 64),
    nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False), nn.Tanh())

D = nn.Sequential(
    nn.Conv2d(3, 64, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),
    *down(64, 128), *down(128, 256), *down(256, 512),
    nn.Conv2d(512, 1, 4, 1, 0, bias=False), nn.Flatten())


def main(epochs=100):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    data = Images(BASE / "gan_images")
    loader = DataLoader(data, batch_size=64, shuffle=True, drop_last=True)
    if len(loader) == 0:
        raise SystemExit("Need at least 64 images in gan_images")

    G.to(device).apply(init)
    D.to(device).apply(init)
    opt_g = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
    loss = nn.BCEWithLogitsLoss()
    fixed = torch.randn(64, 100, 1, 1, device=device)
    OUT.mkdir(exist_ok=True)

    for epoch in range(1, epochs + 1):
        for real in loader:
            real = real.to(device)
            n = real.size(0)
            ones = torch.ones(n, 1, device=device)
            zeros = torch.zeros(n, 1, device=device)
            fake = G(torch.randn(n, 100, 1, 1, device=device))

            d_loss = loss(D(real), ones) + loss(D(fake.detach()), zeros)
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            g_loss = loss(D(fake), ones)
            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

        print(f"epoch {epoch}: D {d_loss.item():.3f}  G {g_loss.item():.3f}")
        with torch.no_grad():
            save_image(G(fixed), OUT / f"epoch_{epoch:03d}.png", normalize=True)
        torch.save(G.state_dict(), OUT / "generator.pt")


if __name__ == "__main__":
    main()