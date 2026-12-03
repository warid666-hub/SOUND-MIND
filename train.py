"""Train and compare the MLP and the 1D CNN.

  python train.py                 # all 3 models, 5-fold CV + final demo models
  python train.py --model cnn     # only the 1D CNN (mlp, cnn, cnn2d)
  python train.py --cv-folds 1    # quicker CV (1 fold only)
  python train.py --skip-cv       # just train the demo models (fast)

Outputs (in ./models): mlp.pt, cnn.pt, cnn2d.pt, results.json, plots/*.png
"""
import argparse, json, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from dataset import load_cache
from features import mfcc_vector
from models import MLP, CNN1D, CNN2D

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def prepare(kind, mel):
    if kind == "mlp":
        return np.stack([mfcc_vector(m) for m in mel]).astype(np.float32)
    x = ((mel + 40) / 40).astype(np.float32)
    return x[:, None] if kind == "cnn2d" else x


def spec_augment(xb):
    """SpecAugment: blank a random band of mel channels and a random block of time frames."""
    xb = xb.clone()
    time_axis = xb.shape[-1]
    for i in range(len(xb)):
        f = int(torch.randint(0, 9, (1,))); f0 = int(torch.randint(0, C.N_MELS - f + 1, (1,)))
        w = int(torch.randint(0, 25, (1,))); w0 = int(torch.randint(0, time_axis - w + 1, (1,)))
        if xb.dim() == 3:
            xb[i, f0:f0 + f, :] = 0; xb[i, :, w0:w0 + w] = 0
        else:
            xb[i, :, f0:f0 + f, :] = 0; xb[i, :, :, w0:w0 + w] = 0
    return xb


@torch.no_grad()
def evaluate(model, X, y, loss_fn):
    model.eval()
    out = model(torch.from_numpy(X).to(DEV))
    yt = torch.from_numpy(y).long().to(DEV)
    top5 = out.topk(min(5, out.shape[1]), dim=1).indices
    top5_acc = (top5 == yt[:, None]).any(1).float().mean().item()
    return loss_fn(out, yt).item(), (out.argmax(1) == yt).float().mean().item(), out.argmax(1).cpu().numpy(), top5_acc


def fit(kind, Xtr, ytr, Xva=None, yva=None, epochs=40, bs=64, seed=0):
    torch.manual_seed(seed)
    n_cls = len(C.CLASSES)
    if kind == "mlp":
        model = MLP(Xtr.shape[1], n_cls)
    elif kind == "cnn":
        model = CNN1D(Xtr.shape[1], n_cls)
    else:
        model = CNN2D(n_cls)
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tl = tc = 0
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:          # BatchNorm needs at least 2 samples
                continue
            xb, yb = Xt[idx], yt[idx]
            if kind != "mlp":
                xb = spec_augment(xb)
            xb, yb = xb.to(DEV), yb.to(DEV)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
            tc += (out.argmax(1) == yb).sum().item()
        sched.step()
        hist["train_loss"].append(tl / len(Xt)); hist["train_acc"].append(tc / len(Xt))
        if Xva is not None:
            vl, va, _, _ = evaluate(model, Xva, yva, loss_fn)
            hist["val_loss"].append(vl); hist["val_acc"].append(va)
    return model, hist


def standardise(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others] + [mu, sd]


def run(kind, data, args):
    mel, y, fold, aug = data
    X = prepare(kind, mel)
    epochs = {"mlp": args.epochs_mlp, "cnn": args.epochs_cnn, "cnn2d": args.epochs_cnn2d}[kind]
    loss_fn = nn.CrossEntropyLoss()
    res = {"epochs": epochs}

    if not args.skip_cv:
        true_all, pred_all, accs, top5s, hists = [], [], [], [], []
        for f in range(1, args.cv_folds + 1):
            tr, va = fold != f, (fold == f) & (aug == 0)
            Xtr, Xva = X[tr], X[va]
            if kind == "mlp":
                Xtr, Xva, _, _ = standardise(Xtr, Xva)
            t0 = time.time()
            model, h = fit(kind, Xtr, y[tr], Xva, y[va], epochs)
            _, acc, pred, t5 = evaluate(model, Xva, y[va], loss_fn)
            accs.append(acc); top5s.append(t5); hists.append(h)
            true_all += list(y[va]); pred_all += list(pred)
            print(f"[{kind}] fold {f}: val acc {acc:.3f}  ({time.time() - t0:.0f}s)")
        p, r, f1, _ = precision_recall_fscore_support(true_all, pred_all, labels=range(len(C.CLASSES)), zero_division=0)
        res.update(
            cv_acc_mean=float(np.mean(accs)), cv_acc_std=float(np.std(accs)), fold_accs=accs,
            cv_top5_mean=float(np.mean(top5s)),
            confusion=confusion_matrix(true_all, pred_all, labels=range(len(C.CLASSES))).tolist(),
            precision=p.tolist(), recall=r.tolist(), f1=f1.tolist(),
            history={k: np.mean([h[k] for h in hists], axis=0).tolist() for k in hists[0]})
        cm = np.array(res["confusion"])
        order = np.argsort(f1)
        res["worst_classes"] = [(C.CLASSES[i], float(f1[i])) for i in order[:8]]
        res["best_classes"] = [(C.CLASSES[i], float(f1[i])) for i in order[::-1][:8]]
        off = cm.copy(); np.fill_diagonal(off, 0)
        pairs = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:10], off.shape))[0]
        res["top_confusions"] = [(C.CLASSES[i], C.CLASSES[j], int(off[i, j])) for i, j in pairs if off[i, j] > 0]
        print(f"[{kind}] CV accuracy: {res['cv_acc_mean']:.3f} +/- {res['cv_acc_std']:.3f}   top-5: {res['cv_top5_mean']:.3f}")
        print(f"[{kind}] hardest classes:", ", ".join(f"{n} ({s:.2f})" for n, s in res["worst_classes"][:5]))
        print(f"[{kind}] most confused:", ", ".join(f"{a}->{b} x{n}" for a, b, n in res["top_confusions"][:5]))

    # Demo model: trained on every fold except DEMO_FOLD, so Mystery Challenge clips are unseen
    tr, va = fold != C.DEMO_FOLD, (fold == C.DEMO_FOLD) & (aug == 0)
    Xtr, Xva = X[tr], X[va]
    ck = {"kind": kind, "classes": C.CLASSES}
    if kind == "mlp":
        Xtr, Xva, mu, sd = standardise(Xtr, Xva)
        ck.update(mean=torch.from_numpy(mu), std=torch.from_numpy(sd), n_in=int(Xtr.shape[1]))
    model, _ = fit(kind, Xtr, y[tr], epochs=epochs)
    _, demo_acc, _, _ = evaluate(model, Xva, y[va], loss_fn)
    res["demo_fold_acc"] = float(demo_acc)
    print(f"[{kind}] demo model accuracy on held-out fold {C.DEMO_FOLD}: {demo_acc:.3f}")
    ck["state"] = {k: v.cpu() for k, v in model.state_dict().items()}
    C.MODELS_DIR.mkdir(exist_ok=True)
    torch.save(ck, C.MODELS_DIR / f"{kind}.pt")
    return res


def make_plots(results):
    out = C.MODELS_DIR / "plots"
    out.mkdir(exist_ok=True)
    for kind, r in results.items():
        if "history" not in r:
            continue
        h = r["history"]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        ax[0].plot(h["train_acc"], label="train"); ax[0].plot(h["val_acc"], label="validation")
        ax[0].set_title(f"{kind.upper()} accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
        ax[1].plot(h["train_loss"], label="train"); ax[1].plot(h["val_loss"], label="validation")
        ax[1].set_title(f"{kind.upper()} loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
        fig.tight_layout(); fig.savefig(out / f"{kind}_curves.png", dpi=130); plt.close(fig)

        cm = np.array(r["confusion"])
        big = len(C.CLASSES) > 20
        fig, ax = plt.subplots(figsize=(13, 11) if big else (6.5, 5.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(C.CLASSES))); ax.set_yticks(range(len(C.CLASSES)))
        ax.set_xticklabels(C.CLASSES, rotation=60, ha="right", fontsize=6 if big else 10)
        ax.set_yticklabels(C.CLASSES, fontsize=6 if big else 10)
        for i in range(0 if big else len(cm)):
            for j in range(len(cm)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{kind.upper()} confusion matrix (5-fold CV)")
        fig.tight_layout(); fig.savefig(out / f"{kind}_confusion.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "cnn", "cnn2d", "all"], default="all")
    ap.add_argument("--epochs-mlp", type=int, default=80)
    ap.add_argument("--epochs-cnn", type=int, default=60)
    ap.add_argument("--epochs-cnn2d", type=int, default=50)
    ap.add_argument("--cv-folds", type=int, default=5, help="run only the first N folds of cross-validation")
    ap.add_argument("--skip-cv", action="store_true")
    args = ap.parse_args()

    data = load_cache()
    kinds = ["mlp", "cnn", "cnn2d"] if args.model == "all" else [args.model]
    results = {k: run(k, data, args) for k in kinds}

    rpath = C.MODELS_DIR / "results.json"
    old = json.loads(rpath.read_text()) if rpath.exists() else {}
    old.update(results)
    scored = {k: v["cv_acc_mean"] for k, v in old.items() if isinstance(v, dict) and "cv_acc_mean" in v}
    if scored:
        old["best"] = max(scored, key=scored.get)
    rpath.write_text(json.dumps(old, indent=2))
    make_plots({k: v for k, v in old.items() if isinstance(v, dict)})
    print("Done. Best model:", old.get("best"))
