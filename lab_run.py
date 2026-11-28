# lab_run.py — 설정 파일 기반 실험 실행기 (P0 인프라)
# 고정 프로토콜: StratifiedGroupKFold 5-fold × seed 3개(기본) = 15회 학습, 검증 fold는 마지막 epoch로 1회 평가
# 결과: results/lab/<실험이름>/ (config.yaml, preds.csv, folds.csv, summary.json) + results/lab/registry.csv 한 줄 추가
# 실행: python lab_run.py configs/p1/p1_00_baseline.yaml
#       python lab_run.py configs/p1/*.yaml          (여러 개 순서대로)
#       python lab_run.py configs/p1/p1_00_baseline.yaml --quick   (fold 1개·epoch 2로 동작 확인만)
import os
import sys
import json
import time
import glob
import argparse
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

try:
    import yaml
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from lab_models import build_model, n_params
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e}")

SPLITS_CSV = "data/colony/splits.csv"
OUT_ROOT = "results/lab"
CUT_Y = 840

DEFAULTS = {
    "data": {"size": [288, 432], "norm": "fold"},      # norm: fold(학습 fold 평균·표준편차) | image(이미지마다 표준화)
    "pretrain": {"init": None, "freeze": False},        # init: 사전학습 가중치(.pt), freeze: 특징 추출부 고정(선형 평가)
    "train": {"epochs": 40, "batch_size": 16, "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-4,
              "momentum": 0.9, "schedule": "cosine", "warmup_epochs": 2, "class_weight": [1.0, 1.0],
              "label_smoothing": 0.0, "amp": True},
    "aug": {"hflip": True, "vflip": True, "brightness": 0.2, "contrast": 0.2, "noise": 0.0, "random_crop": 0.0},
    "eval": {"folds": 5, "seeds": [0, 1, 2]},
}


def merge(base, over):
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_images(df, hw):
    os.makedirs(OUT_ROOT, exist_ok=True)
    cache = os.path.join(OUT_ROOT, f"cache_gray_{hw[0]}x{hw[1]}.npy")
    if os.path.exists(cache):
        arr = np.load(cache)
        if len(arr) == len(df):
            return arr
    arr = np.stack([np.asarray(Image.open(p).convert("L").crop((0, 0, 1280, CUT_Y)).resize((hw[1], hw[0]), Image.BILINEAR))
                    for p in df.path])
    np.save(cache, arr)
    return arr


def augment(x, a):
    """x: (B,1,H,W) 0~1 텐서, GPU에서 배치 단위 증강"""
    B = x.shape[0]
    if a["hflip"]:
        m = torch.rand(B, device=x.device) < 0.5
        x[m] = x[m].flip(-1)
    if a["vflip"]:
        m = torch.rand(B, device=x.device) < 0.5
        x[m] = x[m].flip(-2)
    if a["random_crop"] > 0:   # 면적 (1-random_crop)~1 범위로 잘라 원래 크기로 확대
        H, W = x.shape[-2:]
        s = float(np.sqrt(np.random.uniform(1 - a["random_crop"], 1)))
        h, w = int(H * s), int(W * s)
        y0, x0 = np.random.randint(0, H - h + 1), np.random.randint(0, W - w + 1)
        x = F.interpolate(x[..., y0:y0 + h, x0:x0 + w], size=(H, W), mode="bilinear", align_corners=False)
    if a["brightness"] > 0:
        x = x * (1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * a["brightness"])
    if a["contrast"] > 0:
        mu = x.mean(dim=(2, 3), keepdim=True)
        x = (x - mu) * (1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * a["contrast"]) + mu
    if a["noise"] > 0:
        x = x + torch.randn_like(x) * a["noise"]
    return x


def make_optimizer(model, t):
    if t["optimizer"] == "adamw":
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t["lr"], weight_decay=t["weight_decay"])
    if t["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t["momentum"], weight_decay=t["weight_decay"], nesterov=True)
    raise ValueError(t["optimizer"])


def lr_at(ep, t):
    if ep < t["warmup_epochs"]:
        return (ep + 1) / t["warmup_epochs"]
    if t["schedule"] == "cosine":
        prog = (ep - t["warmup_epochs"]) / max(1, t["epochs"] - t["warmup_epochs"])
        return 0.5 * (1 + np.cos(np.pi * prog))
    return 1.0


def run_fold(cfg, X, y, tr, va, device, seed):
    t, a = cfg["train"], cfg["aug"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(cfg).to(device)
    pre = cfg["pretrain"]
    if pre["init"]:
        sd = torch.load(pre["init"], map_location=device)
        model.features.load_state_dict(sd["features"] if "features" in sd else sd)
    if pre["freeze"]:
        for p in model.features.parameters():
            p.requires_grad = False
    inorm = cfg["data"]["norm"] == "image"
    norm = (lambda x, m, s: (x - x.mean(dim=(1, 2, 3), keepdim=True)) / (x.std(dim=(1, 2, 3), keepdim=True) + 1e-6)) if inorm \
        else (lambda x, m, s: (x - m) / s)
    opt = make_optimizer(model, t)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(t["class_weight"], dtype=torch.float32, device=device),
                               label_smoothing=t["label_smoothing"])
    use_amp = t["amp"] and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    Xtr = torch.from_numpy(X[tr]).float().div(255).unsqueeze(1)
    ytr = torch.from_numpy(y[tr]).long()
    mean, std = Xtr.mean().item(), Xtr.std().item()          # 정규화 통계도 학습 fold에서만 계산
    bs = t["batch_size"]
    for ep in range(t["epochs"]):
        for g in opt.param_groups:
            g["lr"] = t["lr"] * lr_at(ep, t)
        model.train()
        if pre["freeze"]:
            model.features.eval()      # 고정 시 BatchNorm 통계도 사전학습 값 그대로
        perm = torch.randperm(len(tr))
        for i in range(0, len(tr), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            xb = augment(Xtr[idx].to(device), a)
            xb = norm(xb, mean, std)
            yb = ytr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    model.eval()
    with torch.no_grad():
        xv = norm(torch.from_numpy(X[va]).float().div(255).unsqueeze(1).to(device), mean, std)
        prob = torch.cat([torch.softmax(model(xv[i:i + 32]).float(), 1)[:, 1] for i in range(0, len(va), 32)]).cpu().numpy()
    return prob, model


def run(cfg_path, quick=False):
    with open(cfg_path, encoding="utf-8") as f:
        user = yaml.safe_load(f)
    cfg = merge(DEFAULTS, user)
    if quick:
        cfg["train"]["epochs"], cfg["eval"]["seeds"] = 2, [0]
    name = cfg["name"] + ("_quick" if quick else "")
    out = os.path.join(OUT_ROOT, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    df = pd.read_csv(SPLITS_CSV, dtype={"group": str})
    X = load_images(df, cfg["data"]["size"])
    y, groups = df.label.values, df.group.values
    device = "cuda" if torch.cuda.is_available() else "cpu"
    probe = build_model(cfg)
    rf = getattr(probe, "receptive_field", None)
    print(f"\n▶ {name}\n  가설: {cfg.get('hypothesis', '-')}\n  근거: {cfg.get('rationale', '-')}")
    print(f"  파라미터 {n_params(probe):,}개 | 수용 영역 {rf}px (입력 {cfg['data']['size']}, 원본 기준 약 {rf * 1280 / cfg['data']['size'][1] * 290 / 1280:.0f} µm)" if rf else "")

    t0 = time.time()
    fold_rows, pred_rows = [], []
    for seed in cfg["eval"]["seeds"]:
        sgkf = StratifiedGroupKFold(n_splits=cfg["eval"]["folds"], shuffle=True, random_state=seed)
        for k, (tr, va) in enumerate(sgkf.split(X, y, groups)):
            if quick and k > 0:
                break
            prob, _ = run_fold(cfg, X, y, tr, va, device, seed * 100 + k)
            pred = (prob >= 0.5).astype(int)
            fold_rows.append({"seed": seed, "fold": k, "acc": accuracy_score(y[va], pred),
                              "f1": f1_score(y[va], pred, zero_division=0),
                              "auc": roc_auc_score(y[va], prob) if len(set(y[va])) > 1 else np.nan,
                              "bad2good": int(((y[va] == 0) & (pred == 1)).sum())})
            for i, p in zip(va, prob):
                pred_rows.append({"seed": seed, "fold": k, "path": df.path[i], "group": groups[i], "label": y[i], "prob_good": p})
            r = fold_rows[-1]
            print(f"  seed {seed} fold {k}: acc {r['acc']:.3f} auc {r['auc']:.3f} 불량통과 {r['bad2good']}  ({time.time()-t0:.0f}s)")

    fdf, pdf = pd.DataFrame(fold_rows), pd.DataFrame(pred_rows)
    fdf.to_csv(os.path.join(out, "folds.csv"), index=False)
    pdf.to_csv(os.path.join(out, "preds.csv"), index=False)
    # 콜로니 단위: seed별로 그룹 확률 평균 → 정확도 → seed 평균
    col_acc = []
    for s, d in pdf.groupby("seed"):
        g = d.groupby("group").agg(label=("label", "first"), p=("prob_good", "mean"))
        col_acc.append(accuracy_score(g.label, g.p >= 0.5))
    n = len(fdf)
    ci = lambda v: 1.96 * np.nanstd(v, ddof=1) / np.sqrt(n) if n > 1 else np.nan
    summ = {"name": name, "hypothesis": cfg.get("hypothesis", ""), "params": n_params(probe), "receptive_field_px": rf,
            "runs": n, "acc": fdf.acc.mean(), "acc_ci": ci(fdf.acc), "auc": fdf.auc.mean(), "auc_ci": ci(fdf.auc),
            "f1": fdf.f1.mean(), "bad2good_per_seed": fdf.bad2good.sum() / len(cfg["eval"]["seeds"]),
            "colony_acc": float(np.mean(col_acc)), "minutes": (time.time() - t0) / 60, "config": cfg_path}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2, default=float)
    reg = os.path.join(OUT_ROOT, "registry.csv")
    row = pd.DataFrame([{k: v for k, v in summ.items()}])
    if os.path.exists(reg):
        row = pd.concat([pd.read_csv(reg), row], ignore_index=True)
    row.to_csv(reg, index=False)
    print(f"  ■ acc {summ['acc']:.3f} ± {summ['acc_ci']:.3f} (95% CI) | AUC {summ['auc']:.3f} ± {summ['auc_ci']:.3f} | "
          f"콜로니 {summ['colony_acc']:.3f} | 불량통과 {summ['bad2good_per_seed']:.1f}/seed | {summ['minutes']:.1f}분")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--quick", action="store_true", help="fold 1개·epoch 2로 동작 확인만")
    args = ap.parse_args()
    paths = sorted({p for c in args.configs for p in glob.glob(c)})
    if not paths:
        sys.exit("설정 파일을 찾지 못함")
    if not os.path.exists(SPLITS_CSV):
        sys.exit(f"{SPLITS_CSV} 없음")
    for p in paths:
        try:
            run(p, args.quick)
        except Exception as e:
            print(f"  ⚠️ {p} 실패: {e}")


if __name__ == "__main__":
    main()
