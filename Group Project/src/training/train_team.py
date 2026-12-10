"""Fine-tune MiniFASNetV2 on CelebA-Spoof crops -> the team PAD model (ONNX, same interface as the baseline).

    python -m src.training.train_team --work work/team --init sf/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth

Starts from the Minivision pre-trained weights (transfer learning), trains on the train subjects,
keeps the epoch that accepts the fewest validation attacks at the threshold where validation
BPCER = 5 % (early stopping), then
exports ONNX and checks that ONNX Runtime gives the same scores as PyTorch.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import metrics as M
from .data import CONFIG, load_config, load_split
from .minifasnet import LIVE, build, export_onnx


def augment(x, a, gen):
    """x: Bx3xHxW float 0-255 (BGR). Flip, brightness/contrast, blur, small shift - all per sample."""
    b = x.shape[0]
    flip = torch.rand(b, generator=gen) < a["flip"]
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    col = (torch.rand(b, generator=gen) < a["color"])[:, None, None, None]
    contrast = 0.75 + 0.5 * torch.rand(b, 1, 1, 1, generator=gen)
    bright = -25 + 50 * torch.rand(b, 1, 1, 1, generator=gen)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = torch.where(col, (x - mean) * contrast + mean + bright, x)
    blur = torch.rand(b, generator=gen) < a["blur"]
    if blur.any():
        k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
        k = torch.outer(k, k)
        k = (k / k.sum()).expand(3, 1, 5, 5)
        x[blur] = F.conv2d(F.pad(x[blur], (2, 2, 2, 2), mode="replicate"), k, groups=3)
    s = int(a["shift_px"])
    if s:
        h, w = x.shape[2:]
        x = F.pad(x, (s, s, s, s), mode="replicate")
        dx, dy = (int(v) for v in torch.randint(0, 2 * s + 1, (2,), generator=gen))
        x = x[:, :, dy:dy + h, dx:dx + w]
    return x.clamp(0, 255)


def to_tensor(x_uint8):
    return torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float()


@torch.no_grad()
def predict(model, x, batch=512):
    model.eval()
    model.softmax = True
    out = [model(to_tensor(x[i:i + batch]))[:, LIVE].numpy() for i in range(0, len(x), batch)]
    return np.concatenate(out) if out else np.empty(0)


def val_report(scores, y, df, target):
    tau = M.threshold_for_bpcer(scores[y == 1], target)
    r = M.evaluate(scores, y == 1, df["spoof_type"].to_numpy(), tau)
    return {"threshold": tau, "apcer_all": r["apcer_all"]["rate"], "apcer_worst": r["apcer_worst"],
            "bpcer": r["bpcer"]["rate"], "acer": r["acer"], "auc": M.auc(scores, y == 1)}


def train(cfg, work, init_weights, threads=0):
    if threads:
        torch.set_num_threads(threads)
    t_cfg, seed = cfg["train"], cfg["data"]["seed"]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    xtr, ytr, _ = load_split(work, "train")
    xva, yva, dva = load_split(work, "val")
    model = build(cfg["model"]["arch"], cfg["model"].get("dropout", 0.0))
    state = torch.load(init_weights, map_location="cpu", weights_only=True)
    model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=True)
    # labels: live -> class 1 (the class the Pi reads), attack -> class 0; class 2 stays unused
    frozen = [getattr(model, name) for name in t_cfg.get("freeze", [])]  # early layers keep pre-trained features
    for m in frozen:
        for prm in m.parameters():
            prm.requires_grad = False
    params = [prm for prm in model.parameters() if prm.requires_grad]
    opt = torch.optim.AdamW(params, lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"])
    steps = t_cfg["epochs"] * int(np.ceil(len(xtr) / t_cfg["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t_cfg["lr"], total_steps=steps, pct_start=0.15)
    target = cfg["eval"]["target_bpcer"]
    xte, _, _ = load_split(work, "test")
    scores = Path(work) / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    pre_val = predict(model, xva)  # the pre-trained model on the same 1.5x crops: what fine-tuning adds
    np.save(scores / "pretrained_val.npy", pre_val)
    np.save(scores / "pretrained_test.npy", predict(model, xte))
    pre = val_report(pre_val, yva, dva, target)
    history, best, best_state, waited = [{"epoch": 0, **pre}], None, None, 0
    print(f"[train] {len(xtr)} train / {len(xva)} val crops; pre-trained on val: {pre}")
    for epoch in range(1, t_cfg["epochs"] + 1):
        model.train()
        for m in frozen:  # frozen layers keep their batch-norm statistics too
            m.eval()
        model.softmax = False
        order = torch.randperm(len(xtr), generator=gen).numpy()
        t0, total, seen = time.time(), 0.0, 0
        for i in range(0, len(order), t_cfg["batch_size"]):
            idx = np.sort(order[i:i + t_cfg["batch_size"]])
            xb = augment(to_tensor(xtr[idx]), t_cfg["augment"], gen)
            yb = torch.from_numpy(ytr[idx].astype(np.int64))  # 1 live, 0 attack
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total, seen = total + float(loss) * len(idx), seen + len(idx)
        rep = val_report(predict(model, xva), yva, dva, target)
        history.append({"epoch": epoch, "loss": total / seen, "seconds": round(time.time() - t0, 1), **rep})
        print(f"[train] epoch {epoch}: {history[-1]}", flush=True)
        if best is None or (rep["apcer_all"], -rep["auc"]) < (best["apcer_all"], -best["auc"]):
            best, waited = {"epoch": epoch, **rep}, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= t_cfg["patience"]:
                print(f"[train] early stop after epoch {epoch} (best {best['epoch']})")
                break
    model.load_state_dict(best_state)
    np.save(scores / "team_val.npy", predict(model, xva))
    np.save(scores / "team_test.npy", predict(model, xte))
    out = Path(work) / "model"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "team.pt")
    onnx_path = out / f"{cfg['name']}.onnx"
    export_onnx(model, onnx_path)
    parity = onnx_parity(model, onnx_path, xva[:256])
    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    info = {"best": best, "pretrained_on_val": pre, "history": history, "onnx": onnx_path.name, "sha256": sha,
            "size_mb": round(onnx_path.stat().st_size / 1e6, 2), "parity_max_abs_diff": parity,
            "params": int(sum(p.numel() for p in model.parameters())),
            "trainable_params": int(sum(p.numel() for p in params)), "frozen": t_cfg.get("freeze", [])}
    (out / "training.json").write_text(json.dumps(info, indent=2))
    print(f"[train] best epoch {best['epoch']} {onnx_path.name} sha256={sha} parity={parity:.2e}")
    return model, info


def onnx_parity(model, onnx_path, x):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    a = np.concatenate([sess.run(None, {"input": to_tensor(x[i:i + 1]).numpy()})[0][:, LIVE] for i in range(len(x))])
    b = predict(model, x)
    return float(np.max(np.abs(a - b)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default="work/team")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--init", required=True, help="2.7_80x80_MiniFASNetV2.pth (pre-trained)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0, help="override train.epochs")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    train(cfg, args.work, args.init, args.threads)


if __name__ == "__main__":
    main()
