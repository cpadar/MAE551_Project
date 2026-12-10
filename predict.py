#!/usr/bin/env python3
"""
Prints the top predicted classes and the bin decision without and with the trash fallback.
The fallback threshold is read from the weights file (chosen on the validation set).
Made in coordination with Claude AI
"""
import argparse
from pathlib import Path
import torch
from PIL import Image

from train import build_model, build_transforms

RECYCLE = {"cardboard", "glass", "hard_plastic", "metal", "paper"}
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="released weights file, e.g. weights/yolo11x-cls_run1.pt")
    p.add_argument("--image", required=True, help="an image file or a folder of images")
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def main():
    a = parse()
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    meta, t = ck["meta"], ck.get("threshold")
    classes = meta["classes"]
    if t is None:
        print("Note: no fallback threshold in this file (run evaluate.py to choose one); showing baseline only.")

    model, _, _ = build_model(meta["model"], len(classes), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(a.device).eval()
    _, tf = build_transforms(meta["imgsz"], meta["mean"], meta["std"])

    src = Path(a.image).expanduser()
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXTS) if src.is_dir() else [src]
    if not files:
        raise SystemExit(f"No images found at {src}")

    rec = torch.tensor([c in RECYCLE for c in classes])
    print(f"Model: {meta['model']}  |  device: {a.device}"
          + (f"  |  fallback threshold t = {t:.2f}" if t is not None else ""))
    for f in files:
        x = tf(Image.open(f).convert("RGB")).unsqueeze(0).to(a.device)
        logits = model(x).float().cpu()[0]
        probs = logits.softmax(0)
        score = (torch.logsumexp(logits[rec], 0) - torch.logsumexp(logits[~rec], 0)).item()
        p_rec = probs[rec].sum().item()

        top = probs.topk(min(a.topk, len(classes)))
        tops = ", ".join(f"{classes[i]} {v*100:.1f}%" for v, i in zip(top.values.tolist(), top.indices.tolist()))
        base = "RECYCLE" if score >= 0 else "TRASH"
        line = f"\n{f.name}\n   top: {tops}\n   P(recycle) = {p_rec*100:.2f}%   without fallback: {base}"
        if t is not None:
            line += f"   with fallback: {'RECYCLE' if score >= t else 'TRASH'}"
        print(line)


if __name__ == "__main__":
    main()
