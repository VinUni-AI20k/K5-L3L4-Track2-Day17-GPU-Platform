from __future__ import annotations
import numpy as np, torch, torch.nn.functional as F, torchvision
from lab.common import DATA

IMAGE_SIZE, BATCH_SIZE, INFER_BATCH, NUM_WORKERS = 64, 128, 128, 2
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x, self.y = d[f"x_{split}"], d[f"y_{split}"]
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]), int(self.y[i])

def _preproc_gpu(x: torch.Tensor) -> torch.Tensor:
    x = x.permute(0, 3, 1, 2).to(dtype=torch.float32).div_(255.0)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std

def build_model(): return torchvision.models.resnet18(num_classes=10)
def make_optimizer(model): return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
def train_loader(): return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
def infer_loader(): return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)

def train_one_epoch(model, opt, loader, device) -> list[float]:
    use_cuda = (device.type == "cuda")
    if use_cuda:
        model = model.to(memory_format=torch.channels_last)
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    loss_ts = []
    for x, y in loader:
        x = _preproc_gpu(x.to(device, non_blocking=True))
        if use_cuda:
            x = x.to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_ts.append(loss.detach())
    return torch.stack(loss_ts).cpu().tolist()

def prepare_for_inference(model, device):
    model = model.to(device=device, memory_format=torch.channels_last).eval()
    return model.half() if device.type == "cuda" else model

@torch.no_grad()
def infer_step(model, x):
    x = _preproc_gpu(x)
    if next(model.parameters()).dtype == torch.float16:
        x = x.half()
    return model(x.to(memory_format=torch.channels_last))
