"""Deep models: U-Net segmentation (M2), ResNet-18 classifiers (M1) with
global / ROI / fusion inputs, ROI extraction, and latency helpers."""
import copy
import random
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy import ndimage as ndi

DEV = "cuda" if torch.cuda.is_available() else "cpu"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def count_params(*models):
    return sum(p.numel() for m in models for p in m.parameters()) / 1e6


def to_rgb(x):  # (B,1,H,W) in [0,1] -> ImageNet-normalised 3 channels
    return (x.repeat(1, 3, 1, 1) - _MEAN.to(x.device)) / _STD.to(x.device)


def _down(x, size):  # (N,H,W) tensor -> (N,1,size,size) float16
    out = []
    for i in range(0, len(x), 128):
        out.append(F.interpolate(x[i:i + 128].float().unsqueeze(1), size=(size, size),
                                 mode="bilinear", align_corners=False, antialias=True).half())
    return torch.cat(out)


class Data:
    """All tensors stay on CPU; batches are moved to DEV on demand."""
    def __init__(self, x512, m512, y):
        self.x512 = torch.from_numpy(np.asarray(x512))
        self.m512 = torch.from_numpy(np.asarray(m512))
        self.y = torch.from_numpy(np.asarray(y)).long()
        self.x224 = _down(self.x512, 224)
        self.x256 = _down(self.x512, 256)
        self.m256 = _down(self.m512, 256).float() > 0.5


# ----------------------------------------------------------------- ROI ----
def mask_to_box(mask, margin=0.2, jitter=0.0, rng=None):
    """Square box around the largest connected component. None if mask empty."""
    if mask.sum() == 0:
        return None
    lab, n = ndi.label(mask)
    if n > 1:
        sizes = ndi.sum(mask, lab, range(1, n + 1))
        mask = lab == (1 + int(np.argmax(sizes)))
    ys, xs = np.where(mask)
    h, w = ys.max() + 1 - ys.min(), xs.max() + 1 - xs.min()
    side = max(max(h, w) * (1 + 2 * margin), 32)
    cy, cx = (ys.min() + ys.max() + 1) / 2, (xs.min() + xs.max() + 1) / 2
    if jitter > 0:
        cy += rng.uniform(-jitter, jitter) * side
        cx += rng.uniform(-jitter, jitter) * side
    H, W = mask.shape
    y0, y1 = max(int(round(cy - side / 2)), 0), min(int(round(cy + side / 2)), H)
    x0, x1 = max(int(round(cx - side / 2)), 0), min(int(round(cx + side / 2)), W)
    return None if (y1 - y0 < 16 or x1 - x0 < 16) else (y0, y1, x0, x1)


def crop_resize(x, box, size=224):  # x: (H,W) -> (1,size,size)
    y0, y1, x0, x1 = box
    c = x[y0:y1, x0:x1][None, None].float()
    return F.interpolate(c, size=(size, size), mode="bilinear", align_corners=False)[0]


def gt_boxes(data, idx, margin=0.2):
    return {int(i): mask_to_box(data.m512[i].numpy() > 0, margin) for i in idx}


# --------------------------------------------------------- augmentation ----
def augment(x, m=None):
    """Random flip / rotation (+-10 deg) / scale (+-10 %) / brightness & contrast."""
    B, dev = x.shape[0], x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * (10 * np.pi / 180)
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.1
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1] = c * flip / sc, -s / sc
    theta[:, 1, 0], theta[:, 1, 1] = s * flip / sc, c / sc
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    x = x * (1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.15) \
        + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.05
    x = x.clamp(0, 1)
    if m is not None:
        m = (F.grid_sample(m, grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5).float()
    return x, m


# ------------------------------------------------------- segmentation (M2) ----
def seg_loss(logit, m):
    bce = F.binary_cross_entropy_with_logits(logit, m)
    p = torch.sigmoid(logit)
    inter = (p * m).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def predict_seg(model, data, idx, bs=32):
    """Returns binary masks at 256x256 (n,256,256) and ROI boxes (512-px coordinates)."""
    model.eval()
    preds, boxes = [], {}
    for s in range(0, len(idx), bs):
        ids = idx[s:s + bs]
        x = data.x256[torch.from_numpy(ids)].float().to(DEV)
        prob = torch.sigmoid(model(to_rgb(x)))
        preds.append((prob > 0.5).cpu())
        up = F.interpolate(prob, size=(512, 512), mode="bilinear", align_corners=False) > 0.5
        for j, i in enumerate(ids):
            boxes[int(i)] = mask_to_box(up[j, 0].cpu().numpy())
    return torch.cat(preds)[:, 0].numpy(), boxes


def _val_dice(model, data, va):
    pred, _ = predict_seg(model, data, va)
    gt = data.m256[torch.from_numpy(va)][:, 0].numpy()
    inter = (pred & gt).sum((1, 2)); den = pred.sum((1, 2)) + gt.sum((1, 2))
    return float((2 * inter / np.maximum(den, 1)).mean())


def train_seg(data, tr, va, pretrained, seed, epochs=40, bs=16, patience=8):
    set_seed(seed)
    model = smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None,
                     in_channels=3, classes=1).to(DEV)
    lr = 3e-4 if pretrained else 1e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    rng = np.random.default_rng(seed)
    best, state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), bs):
            ids = torch.from_numpy(perm[s:s + bs])
            if len(ids) < 2:
                continue
            x = data.x256[ids].float().to(DEV)
            m = data.m256[ids].float().to(DEV)
            x, m = augment(x, m)
            loss = seg_loss(model(to_rgb(x)), m)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        d = _val_dice(model, data, va)
        if d > best + 1e-4:
            best, state, bad = d, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model


def otsu_masks(data, idx):
    """Baseline S0: Otsu threshold + largest connected component (no training)."""
    from skimage.filters import threshold_otsu
    out = []
    for i in idx:
        x = data.x256[i, 0].float().numpy()
        m = x > threshold_otsu(x)
        lab, n = ndi.label(m)
        if n > 1:
            m = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
        out.append(m)
    return np.stack(out)


# ----------------------------------------------------- classification (M1) ----
class Net(nn.Module):
    """mode: 'full' (global image), 'roi' (ROI crop only) or 'fusion' (both streams,
    shared ResNet-18 backbone, concatenated 2x512 features)."""
    def __init__(self, mode, pretrained):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        bb = torchvision.models.resnet18(weights=w)
        bb.fc = nn.Identity()
        self.bb, self.mode = bb, mode
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(512 * (2 if mode == "fusion" else 1), 3)

    def forward(self, xg=None, xr=None):
        if self.mode == "full":
            f = self.bb(xg)
        elif self.mode == "roi":
            f = self.bb(xr)
        else:
            f = torch.cat([self.bb(xg), self.bb(xr)], 1)
        return self.head(self.drop(f))


def get_batch(data, ids, mode, boxes=None, train=False, rng=None):
    xg = xr = None
    t = torch.from_numpy(ids)
    if mode in ("full", "fusion"):
        xg = data.x224[t].float().to(DEV)
    if mode in ("roi", "fusion"):
        crops = []
        for i in ids:
            if train:  # GT box with random margin and shift (teacher forcing + robustness)
                b = mask_to_box(data.m512[i].numpy() > 0, margin=rng.uniform(0.1, 0.3),
                                jitter=0.1, rng=rng)
            else:      # predicted (or oracle) box; fall back to the whole slice if none
                b = boxes.get(int(i))
            crops.append(data.x224[i].float() if b is None else crop_resize(data.x512[i], b))
        xr = torch.stack(crops).to(DEV)
    if train:
        xg = augment(xg)[0] if xg is not None else None
        xr = augment(xr)[0] if xr is not None else None
    return (to_rgb(xg) if xg is not None else None), (to_rgb(xr) if xr is not None else None)


@torch.no_grad()
def predict_cls(model, data, idx, mode, boxes=None, bs=64):
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        xg, xr = get_batch(data, idx[s:s + bs], mode, boxes)
        out.append(model(xg, xr).float().cpu())
    return torch.cat(out).numpy()


def train_cls(data, tr, va, mode, pretrained, seed, val_boxes=None,
              epochs=30, bs=32, lr=3e-4, patience=6):
    """Early stopping and model selection on validation NLL."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(mode, pretrained).to(DEV)
    counts = torch.bincount(data.y[torch.from_numpy(tr)], minlength=3).float()
    w = (counts.sum() / (3 * counts.clamp(min=1))).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    yva = data.y[torch.from_numpy(va)]
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), bs):
            ids = perm[s:s + bs]
            if len(ids) < 2:
                continue
            xg, xr = get_batch(data, ids, mode, train=True, rng=rng)
            y = data.y[torch.from_numpy(ids)].to(DEV)
            loss = F.cross_entropy(model(xg, xr), y, weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        v = float(F.cross_entropy(torch.from_numpy(predict_cls(model, data, va, mode, val_boxes)), yva))
        if v < best - 1e-4:
            best, state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model


# ------------------------------------------------------------------ cost ----
def time_fn(fn, items, warmup=5):
    """Median per-item latency in ms (batch size 1, includes pre/post-processing)."""
    for i in items[:warmup]:
        fn(i)
    sync()
    ts = []
    for i in items:
        t = time.perf_counter(); fn(i); sync(); ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))
