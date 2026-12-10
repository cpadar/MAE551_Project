#!/usr/bin/env python3
"""
Fine-tune a CNN (Ultralytics YOLO11-cls) or a vision transformer (DeiT-S)
with an identical pipeline: same data, augmentation, optimizer, schedule, epochs and early
stopping. Only input normalization differs (each model uses its own pretraining statistics).
Requires a GPU.
Made in coordination with Claude AI
"""
import argparse, csv, json, math, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as T


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="yolo11x-cls | deit_small_patch16_224 | any timm model name")
    p.add_argument("--data", default="data/processed", help="folder containing train/ and val/")
    p.add_argument("--out", default="runs", help="where run folders are saved")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=2, help="warmup epochs")
    p.add_argument("--patience", type=int, default=8, help="early stopping on val accuracy")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="tiny subset, 2 epochs, to test the pipeline")
    return p.parse_args()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class YOLOCls(nn.Module):
    """Ultralytics classifier wrapped to return raw logits in both train and eval mode."""
    def __init__(self, name, nc, pretrained=True):
        super().__init__()
        from ultralytics import YOLO
        from ultralytics.nn.tasks import ClassificationModel
        src = f"{name}.pt" if pretrained else f"{name}.yaml"   # .yaml builds the architecture only
        m = YOLO(src).model
        ClassificationModel.reshape_outputs(m, nc)             # new head with nc outputs
        self.m = m.float()
        for p in self.m.parameters():
            p.requires_grad_(True)

    def forward(self, x):
        out = self.m(x)
        if self.training:
            return out
        if isinstance(out, (tuple, list)):                     # eval returns (probs, logits)
            return out[1]
        return torch.log(out.clamp_min(1e-12))                 # probs only -> log-probs (same softmax)


def build_model(name, nc, pretrained=True):
    """Returns (model, mean, std). pretrained=False builds the architecture for loading saved weights."""
    name = name.replace(".pt", "")
    if name.startswith("yolo"):
        return YOLOCls(name, nc, pretrained), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)   # YOLO uses [0,1] input
    import timm
    from timm.data import resolve_data_config
    m = timm.create_model(name, pretrained=pretrained, num_classes=nc)
    cfg = resolve_data_config({}, model=m)
    return m, tuple(cfg["mean"]), tuple(cfg["std"])


def build_transforms(imgsz, mean, std):
    train = T.Compose([
        T.Resize(int(imgsz * 1.15)),
        T.RandomRotation(30),
        T.RandomResizedCrop(imgsz, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    evaluate = T.Compose([T.Resize((imgsz, imgsz)), T.ToTensor(), T.Normalize(mean, std)])
    return train, evaluate


@torch.no_grad()
def evaluate(model, dl, crit, dev, nc):
    model.eval()
    loss = correct = n = 0
    per_cls = torch.zeros(nc, 2)    # [correct, total]
    for x, y in dl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss += crit(logits.float(), y).item() * len(y)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item(); n += len(y)
        for c in range(nc):
            m = y == c
            per_cls[c, 0] += (pred[m] == c).sum().item(); per_cls[c, 1] += m.sum().item()
    recall = (per_cls[:, 0] / per_cls[:, 1].clamp_min(1)).tolist()
    return loss / n, correct / n, recall


def main():
    a = parse()
    if not torch.cuda.is_available():
        raise SystemExit("train.py requires an NVIDIA GPU (torch.cuda.is_available() is False).")
    seed_all(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    data = Path(a.data).expanduser()

    probe = datasets.ImageFolder(data / "train")
    classes, nc = probe.classes, len(probe.classes)
    model, mean, std = build_model(a.model, nc)
    model.to(dev)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    tf_train, tf_eval = build_transforms(a.imgsz, mean, std)
    train_ds = datasets.ImageFolder(data / "train", tf_train)
    val_ds = datasets.ImageFolder(data / "val", tf_eval)
    assert train_ds.classes == val_ds.classes == classes

    epochs = a.epochs
    if a.quick:
        g = torch.Generator().manual_seed(0)
        train_ds = Subset(train_ds, torch.randperm(len(train_ds), generator=g)[:512].tolist())
        val_ds = Subset(val_ds, torch.randperm(len(val_ds), generator=g)[:256].tolist())
        epochs = 2

    train_dl = DataLoader(train_ds, a.batch, shuffle=True, num_workers=a.workers,
                          pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, a.batch * 2, shuffle=False, num_workers=a.workers, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = len(train_dl)
    warm, total = max(1, min(a.warmup, epochs) * steps), epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    crit = nn.CrossEntropyLoss()     # no label smoothing: keeps confidence usable for the fallback

    name = a.model.replace(".pt", "")
    run = Path(a.out).expanduser() / f"{name}_s{a.seed}{'_quick' if a.quick else ''}"
    run.mkdir(parents=True, exist_ok=True)
    meta = {"model": name, "classes": classes, "mean": mean, "std": std, "imgsz": a.imgsz,
            "params_M": round(n_params, 2),
            **{k: v for k, v in vars(a).items() if k not in ("model", "data", "out")}}
    (run / "config.json").write_text(json.dumps(meta, indent=2))

    print(f"Model {name}: {n_params:.2f}M params | classes: {classes}")
    print(f"Train {len(train_ds)} | Val {len(val_ds)} | {epochs} epochs | run dir: {run}")

    hist = open(run / "history.csv", "w", newline="")
    hw = csv.writer(hist)
    hw.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "min_class_recall", "secs"])

    best_acc, best_ep, bad = -1.0, 0, 0
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time()
        tl = tc = tn = 0
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = crit(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tl += loss.item() * len(y); tc += (logits.argmax(1) == y).sum().item(); tn += len(y)

        vl, va, rec = evaluate(model, val_dl, crit, dev, nc)
        worst = min(range(nc), key=lambda c: rec[c])
        secs = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        hw.writerow([ep, f"{lr:.2e}", f"{tl/tn:.4f}", f"{tc/tn:.4f}", f"{vl:.4f}", f"{va:.4f}",
                     f"{rec[worst]:.4f}", f"{secs:.0f}"]); hist.flush()
        print(f"ep {ep:3d} | train loss {tl/tn:.3f} acc {tc/tn:.3f} | val loss {vl:.3f} acc {va:.3f} "
              f"| worst: {classes[worst]} {rec[worst]:.3f} | {secs:.0f}s", flush=True)

        if va > best_acc:
            best_acc, best_ep, bad = va, ep, 0
            torch.save({"state_dict": model.state_dict(), "meta": meta, "epoch": ep}, run / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"Early stop: no val improvement for {a.patience} epochs")
                break

    hist.close()
    print(f"\nBest val acc {best_acc:.4f} at epoch {best_ep} -> {run / 'best.pt'}")
    print("Run evaluate.py on this checkpoint to choose the fallback threshold and get test results.")


if __name__ == "__main__":
    main()
