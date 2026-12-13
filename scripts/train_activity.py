"""Train and evaluate the delivery-outcome classifier on extracted features.

Evaluation protocol (all splits are by MATCH, from data/splits.csv):
  1. K-fold cross-validation: each fold is the test set once and the model trains on the rest.
     Out-of-fold predictions give an overall confusion matrix and macro-F1.
  2. Final model: trained on train+val folds and evaluated once on the held-out
     test fold (fold 0). These are the weights we ship.

Usage:
    python scripts/train_activity.py --data data --out outputs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.activity.model import ACTIVITIES, build_model  # noqa: E402


def load(data: Path, features_dir: str = "features"):
    man = pd.read_csv(data / "manifest.csv").merge(pd.read_csv(data / "splits.csv"), on="clip_id")
    feats = {cid: np.load(data / features_dir / f"{cid}.npy").astype(np.float32) for cid in man.clip_id}
    man["y"] = man.label.map({a: i for i, a in enumerate(ACTIVITIES)})
    return man, feats


def train_model(X: list[np.ndarray], y: np.ndarray, in_dim: int, t: int, epochs: int, seed: int,
                device: str, kind: str = "concat") -> nn.Module:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(kind, in_dim, len(ACTIVITIES), t).to(device)
    counts = np.bincount(y, minlength=len(ACTIVITIES)).astype(np.float32)
    w = torch.tensor(np.where(counts > 0, counts.sum() / (len(ACTIVITIES) * np.maximum(counts, 1)), 0.0),
                     dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * max(1, int(np.ceil(len(y) / 16))))
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(y))
        for s in range(0, len(order), 16):
            b = order[s:s + 16]
            # pick a random augmented view per clip
            xb = np.stack([X[i][rng.integers(len(X[i]))] for i in b])
            xb = torch.tensor(xb, device=device)
            noise = 0.02 * torch.randn_like(xb)
            xb = xb + (noise * (xb != 0) if kind == "gated" else noise)     # keep missing close-ups at zero
            logits, _ = model(xb)
            loss = loss_fn(logits, torch.tensor(y[b], device=device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict(model, X: list[np.ndarray], device: str) -> np.ndarray:
    xb = torch.tensor(np.stack([x[0] for x in X]), device=device)
    logits, _ = model(xb)
    return torch.softmax(logits, -1).cpu().numpy()


def report(y_true, probs, title):
    y_pred = probs.argmax(1)
    labels = list(range(len(ACTIVITIES)))
    return {
        "set": title, "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class": classification_report(y_true, y_pred, labels=labels, target_names=ACTIVITIES,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_cm(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(ACTIVITIES)), ACTIVITIES, rotation=30)
    ax.set_yticks(range(len(ACTIVITIES)), ACTIVITIES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--features-dir", default="features", help="folder inside --data to read from")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", choices=["concat", "gated"], default="concat",
                    help="gated: umpire/striker close-ups added through learned gates (needs --crop-detector features)")
    ap.add_argument("--ensemble", type=int, default=1, help="models trained with different seeds and averaged")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    man, feats = load(args.data, args.features_dir)
    meta_p = args.data / args.features_dir / "_meta.json"
    meta = json.load(open(meta_p)) if meta_p.exists() else {}
    use_signal, use_crops = meta.get("use_signal", True), meta.get("use_crops", False)
    t, in_dim = next(iter(feats.values())).shape[1:]
    X = [feats[c] for c in man.clip_id]
    y = man.y.to_numpy()
    folds = man.fold.to_numpy()
    # external test clips (force:test) are never used for training, in any fold
    forced = man.force_test.to_numpy().astype(bool) if "force_test" in man else np.zeros(len(man), bool)
    if args.model == "gated":
        assert use_crops and use_signal, "--model gated needs features made with --crop-detector"

    def fit(tr, seed):
        return [train_model([X[i] for i in tr], y[tr], in_dim, t, args.epochs, seed + 100 * j, device, args.model)
                for j in range(args.ensemble)]

    def avg_predict(models, idx):
        return np.mean([predict(m, [X[i] for i in idx], device) for m in models], axis=0)

    (args.out / "metrics").mkdir(parents=True, exist_ok=True)
    (args.out / "weights").mkdir(parents=True, exist_ok=True)
    print(f"{len(y)} clips, T={t}, D={in_dim}, class counts={dict(man.label.value_counts())}")

    # 1. cross-validation
    oof = np.zeros((len(y), len(ACTIVITIES)), np.float32)
    fold_scores = []
    for f in sorted(set(folds)):
        tr, te = np.where((folds != f) & ~forced)[0], np.where(folds == f)[0]
        oof[te] = avg_predict(fit(tr, args.seed + int(f)), te)
        acc = accuracy_score(y[te], oof[te].argmax(1))
        fold_scores.append(acc)
        print(f"  fold {f}: n={len(te)} acc={acc:.3f}")
    cv = report(y, oof, "cross_validation_out_of_fold")
    cv["fold_accuracy"] = [round(float(a), 4) for a in fold_scores]
    plot_cm(cv["confusion_matrix"], f"CV (acc {cv['accuracy']:.2f}, F1 {cv['macro_f1']:.2f})",
            args.out / "metrics" / "activity_cv_confusion.png")

    # sanity check: how far does clip length alone get? (sources have different typical lengths)
    from sklearn.linear_model import LogisticRegression
    ld = np.log(man.duration_s.to_numpy(dtype=float)).reshape(-1, 1)
    dur_pred = np.zeros_like(y)
    for f in sorted(set(folds)):
        tr, te = (folds != f) & ~forced, folds == f
        if len(set(y[tr])) > 1:
            dur_pred[te] = LogisticRegression(max_iter=1000).fit(ld[tr], y[tr]).predict(ld[te])
        else:
            dur_pred[te] = y[tr][0]
    cv["duration_only_baseline_accuracy"] = round(float(accuracy_score(y, dur_pred)), 4)
    print(f"  duration-only baseline acc={cv['duration_only_baseline_accuracy']:.3f} (should be well below the model)")

    # 2. final model: train on train+val, test on held-out fold 0
    tr, te = np.where(man.split != "test")[0], np.where(man.split == "test")[0]
    final = fit(tr, args.seed)
    test_probs = avg_predict(final, te)
    test = report(y[te], test_probs, "held_out_test")
    ext = forced[te]
    if ext.any():
        test["external_test_subset"] = {"n": int(ext.sum()), "accuracy": round(
            float(accuracy_score(y[te][ext], test_probs[ext].argmax(1))), 4)}
        print("external test subset:", test["external_test_subset"])
    plot_cm(test["confusion_matrix"], f"Test (acc {test['accuracy']:.2f}, F1 {test['macro_f1']:.2f})",
            args.out / "metrics" / "activity_test_confusion.png")

    torch.save({"state_dicts": [m.state_dict() for m in final], "model": args.model, "in_dim": int(in_dim), "t": int(t),
                "classes": ACTIVITIES, "use_signal": use_signal, "use_crops": use_crops}, args.out / "weights" / "activity_classifier.pt")
    json.dump({"cross_validation": cv, "test": test}, open(args.out / "metrics" / "activity_metrics.json", "w"), indent=2)
    print(f"\nCV : acc={cv['accuracy']:.3f} macroF1={cv['macro_f1']:.3f}")
    print(f"Test: acc={test['accuracy']:.3f} macroF1={test['macro_f1']:.3f} (n={test['n']})")
    print("saved", args.out / "weights" / "activity_classifier.pt")


if __name__ == "__main__":
    main()
