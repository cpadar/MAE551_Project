#!/usr/bin/env python3
"""
evaluate.py - Evaluate trained models on the validation and test sets.
Made in coordination with Claude AI
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from train import build_model, build_transforms

RECYCLE = {"cardboard", "glass", "hard_plastic", "metal", "paper"}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True, help="one or more .pt files")
    p.add_argument("--data", default="data/processed", help="folder containing val/ and test/")
    p.add_argument("--target-frr", type=float, default=0.02, help="max false-recycle rate allowed on val")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model, _, _ = build_model(meta["model"], len(meta["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), meta, ck.get("threshold")


@torch.no_grad()
def predict_logits(model, ds, batch, workers, device):
    """Full fp32 so confidences near 1.0 are not rounded away."""
    dl = DataLoader(ds, batch, shuffle=False, num_workers=workers, pin_memory=device == "cuda")
    return torch.cat([model(x.to(device)).float().cpu() for x, _ in dl])


def recycle_score(logits, classes):
    """log P(recycle) - log P(trash), computed with logsumexp (stable, never saturates)."""
    rec = torch.tensor([c in RECYCLE for c in classes])
    return (torch.logsumexp(logits[:, rec], 1) - torch.logsumexp(logits[:, ~rec], 1)).numpy()


def bin_metrics(pred_rec, true_rec):
    trash = ~true_rec
    frr = (pred_rec & trash).sum() / trash.sum()            # trash sent to recycling
    mrr = (~pred_rec & true_rec).sum() / true_rec.sum()     # recyclables sent to trash
    return float((pred_rec == true_rec).mean()), float(frr), float(mrr)


def pick_t(score, true_rec, target):
    """Smallest threshold with at most `target` of val trash scoring >= t."""
    trash = np.sort(score[~true_rec])
    k = int(np.floor(target * len(trash)))
    return float(np.nextafter(trash[len(trash) - k - 1], np.inf)) if k < len(trash) else float(-np.inf)


def main():
    a = parse()
    data = Path(a.data).expanduser()
    print(f"Device: {a.device}")
    for w in a.weights:
        model, meta, stored_t = load(w, a.device)
        classes = meta["classes"]
        _, tf_eval = build_transforms(meta["imgsz"], meta["mean"], meta["std"])
        val_ds = datasets.ImageFolder(data / "val", tf_eval)
        test_ds = datasets.ImageFolder(data / "test", tf_eval)
        assert val_ds.classes == test_ds.classes == classes, "dataset classes do not match the model"

        lv = predict_logits(model, val_ds, a.batch, a.workers, a.device)
        lt = predict_logits(model, test_ds, a.batch, a.workers, a.device)
        yv, yt = np.array(val_ds.targets), np.array(test_ds.targets)

        pred = lt.argmax(1).numpy()
        cm = confusion_matrix(yt, pred, labels=list(range(len(classes))))
        recall = cm.diagonal() / cm.sum(1)

        sv, st = recycle_score(lv, classes), recycle_score(lt, classes)
        rv = np.array([classes[l] in RECYCLE for l in yv])
        rt = np.array([classes[l] in RECYCLE for l in yt])
        t = pick_t(sv, rv, a.target_frr)
        acc0, frr0, mrr0 = bin_metrics(st >= 0.0, rt)
        acct, frrt, mrrt = bin_metrics(st >= t, rt)
        _, vfrr, _ = bin_metrics(sv >= t, rv)

        print(f"\n=== {Path(w).name}  ({meta['model']}) ===")
        print(f"Test accuracy        {(pred == yt).mean():.4f}")
        print(f"Test macro F1        {f1_score(yt, pred, average='macro'):.4f}")
        print("Per-class recall:")
        for c, r in zip(classes, recall):
            print(f"   {c:<14}{r:.4f}")
        print(f"Recycle-vs-trash AUROC   {roc_auc_score(rt, st):.4f}")
        print(f"Fallback threshold t     {t:.3f}  (chosen on val: val FRR {vfrr:.3f}, target <= {a.target_frr})"
              + (f"  [stored in weights: {stored_t:.3f}]" if stored_t is not None else ""))
        print(f"{'':<22}{'bin acc':>9}{'FRR':>8}{'MRR':>8}")
        print(f"{'Without fallback':<22}{acc0:>9.4f}{frr0:>8.4f}{mrr0:>8.4f}")
        print(f"{'With fallback':<22}{acct:>9.4f}{frrt:>8.4f}{mrrt:>8.4f}")
        print("FRR = trash sent to recycling, MRR = recyclables sent to trash")
        del model
        if a.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
