# lab_p2.py — P2 전이학습 실험: DINOv2를 '고정'할 때와 '일부·전체를 다시 학습'할 때 비교
# 프로토콜은 P1과 동일: StratifiedGroupKFold 5-fold × seed 3 (같은 분할) → lab_compare.py로 쌍 비교 가능
# 실행: python lab_p2.py                      (전체 실험)
#       python lab_p2.py p2_00_frozen p2_02_ft_last2
#       python lab_p2.py p2_02_ft_last2 --quick   (fold 1개·epoch 1 동작 확인)
import os
import sys
import json
import time
import argparse
import warnings

warnings.filterwarnings("ignore")

import numpy as np

try:
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    import lab_run as L
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e}")

HW = (280, 420)                      # 14(패치 크기)의 배수
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
AUG = {"hflip": True, "vflip": True, "brightness": 0.2, "contrast": 0.2, "noise": 0.0, "random_crop": 0.0}

EXPS = {
    "p2_00_frozen": dict(
        mode="frozen", repo="facebook/dinov2-small", class_weight=None,
        hypothesis="기준: DINOv2 ViT-S 고정 특징 + 로지스틱 회귀 (실험 D)를 새 프로토콜(5-fold × seed 3)로 재측정",
        rationale="P2의 모든 비교 기준. 기존 0.848은 seed 1개 결과"),
    "p2_01_frozen_cost": dict(
        mode="frozen", repo="facebook/dinov2-small", class_weight={0: 2.0, 1: 1.0},
        hypothesis="고정 특징에서도 bad 가중치 2배는 정확도 손실 없이 불량 통과를 줄인다",
        rationale="P1 p1_16: 비용 민감 학습으로 불량 통과 −35% — 사전학습 특징에도 통하는지"),
    "p2_02_ft_last2": dict(
        mode="finetune", repo="facebook/dinov2-small", unfreeze=2, lr_backbone=1e-5, lr_head=1e-3, epochs=20, cw=[2.0, 1.0],
        hypothesis="마지막 2개 블록만 다시 학습하면 위상차 이미지에 맞게 적응해 고정보다 개선",
        rationale="저자원 미세조정이 고정 특징을 능가했다는 보고 (Roth et al., 2024) / 앞쪽 층은 범용 특징이라 고정"),
    "p2_03_ft_last4": dict(
        mode="finetune", repo="facebook/dinov2-small", unfreeze=4, lr_backbone=1e-5, lr_head=1e-3, epochs=20, cw=[2.0, 1.0],
        hypothesis="4개 블록까지 풀면 2개와 비슷하거나, 표본 55개에서는 과적합으로 하락",
        rationale="다시 학습하는 범위와 과적합의 트레이드오프"),
    "p2_04_ft_full": dict(
        mode="finetune", repo="facebook/dinov2-small", unfreeze=12, lr_backbone=1e-5, lr_head=1e-3, epochs=20, cw=[2.0, 1.0],
        hypothesis="전체 미세조정은 2,200만 파라미터를 표본 55개로 움직여 과적합 → 고정보다 나쁘다",
        rationale="실험 A(ResNet18 전체 미세조정 0.803) < 실험 D(DINOv2 고정 0.848)"),
    "p2_05_frozen_base": dict(
        mode="frozen", repo="facebook/dinov2-base", class_weight=None,
        hypothesis="더 큰 백본(ViT-B, 8,600만)의 고정 특징은 ViT-S보다 좋다",
        rationale="DINOv2 논문에서 백본이 클수록 linear probe 성능 상승 (Oquab et al., 2023) — 고정이면 과적합 위험 없이 큰 모델 사용 가능"),
    "p2_06_frozen_inorm": dict(
        mode="frozen", repo="facebook/dinov2-small", class_weight=None, inorm=True,
        hypothesis="DINOv2 고정 특징도 입력을 이미지별로 표준화하면 개선 (접시마다 다른 밝기·대비 제거)",
        rationale="P3a: 처음부터 학습한 CNN에서 이미지별 표준화만으로 Acc +0.053, AUC +0.073 (p3_00 vs p1_17) / 오답이 접시 단위로 몰리는 현상"),
}


class Net(nn.Module):
    def __init__(self, repo, n_classes=2):
        super().__init__()
        self.m = AutoModel.from_pretrained(repo)
        self.head = nn.Linear(self.m.config.hidden_size * 2, n_classes)

    def feat(self, x):
        h = self.m(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)      # [CLS, 패치 평균]

    def forward(self, x):
        return self.head(self.feat(x))


def prep(xb, inorm=False):
    """(B,1,H,W) 0~1 흑백 → 3채널. inorm=True면 이미지마다 표준화(평균 0·표준편차 1), 아니면 ImageNet 정규화"""
    if inorm:
        xb = (xb - xb.mean(dim=(1, 2, 3), keepdim=True)) / (xb.std(dim=(1, 2, 3), keepdim=True) + 1e-6)
        return xb.repeat(1, 3, 1, 1)
    return (xb.repeat(1, 3, 1, 1) - MEAN.to(xb.device)) / STD.to(xb.device)


@torch.no_grad()
def extract(repo, X, device, inorm=False):
    os.makedirs("results/lab/feats", exist_ok=True)
    path = f"results/lab/feats/{repo.split('/')[-1]}_{HW[0]}x{HW[1]}{'_inorm' if inorm else ''}.npy"
    if os.path.exists(path):
        f = np.load(path)
        if len(f) == len(X):
            return f
    net = Net(repo).eval().to(device)
    out = []
    for i in range(0, len(X), 16):
        xb = torch.from_numpy(X[i:i + 16]).float().div(255).unsqueeze(1).to(device)
        out.append(net.feat(prep(xb, inorm)).float().cpu().numpy())
    f = np.concatenate(out)
    np.save(path, f)
    return f


def fold_frozen(e, feats, y, groups, tr, va):
    inner = list(GroupKFold(n_splits=4).split(feats[tr], y[tr], groups[tr]))   # C는 학습 fold 안에서만 선택
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-4, 1, 11), cv=inner, scoring="roc_auc", max_iter=5000,
        class_weight=e["class_weight"] or "balanced"))
    clf.fit(feats[tr], y[tr])
    return clf.predict_proba(feats[va])[:, 1]


def fold_finetune(e, X, y, tr, va, device, seed, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(e["repo"]).to(device)
    for p in net.m.parameters():
        p.requires_grad = False
    layers = net.m.encoder.layer
    for blk in layers[len(layers) - e["unfreeze"]:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in net.m.layernorm.parameters():
        p.requires_grad = True
    bb = [p for p in net.m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb, "lr": e["lr_backbone"]}, {"params": net.head.parameters(), "lr": e["lr_head"]}],
                            weight_decay=0.01)
    base_lrs = [e["lr_backbone"], e["lr_head"]]
    sched = {"epochs": epochs, "warmup_epochs": 2, "schedule": "cosine"}
    crit = nn.CrossEntropyLoss(weight=torch.tensor(e["cw"], dtype=torch.float32, device=device))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    Xtr = torch.from_numpy(X[tr]).float().div(255).unsqueeze(1)
    ytr = torch.from_numpy(y[tr]).long()
    for ep in range(epochs):
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * L.lr_at(ep, sched)
        net.train()
        perm = torch.randperm(len(tr))
        for i in range(0, len(tr), 16):
            idx = perm[i:i + 16]
            if len(idx) < 2:
                continue
            xb = prep(L.augment(Xtr[idx].to(device), AUG))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                loss = crit(net(xb), ytr[idx].to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    net.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(va), 32):
            xb = torch.from_numpy(X[va[i:i + 32]]).float().div(255).unsqueeze(1).to(device)
            probs.append(torch.softmax(net(prep(xb)).float(), 1)[:, 1].cpu().numpy())
    del net
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(probs)


def run(name, quick=False):
    e = EXPS[name]
    tag = name + ("_quick" if quick else "")
    out = os.path.join(L.OUT_ROOT, tag)
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(L.SPLITS_CSV, dtype={"group": str})
    X = L.load_images(df, list(HW))
    y, groups = df.label.values, df.group.values
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [0] if quick else [0, 1, 2]
    epochs = 1 if quick else e.get("epochs", 0)
    print(f"\n▶ {tag}\n  가설: {e['hypothesis']}\n  근거: {e['rationale']}")
    t0 = time.time()
    feats = extract(e["repo"], X, device, e.get("inorm", False)) if e["mode"] == "frozen" else None
    rows, preds = [], []
    for seed in seeds:
        sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for k, (tr, va) in enumerate(sg.split(X, y, groups)):
            if quick and k > 0:
                break
            prob = fold_frozen(e, feats, y, groups, tr, va) if e["mode"] == "frozen" \
                else fold_finetune(e, X, y, tr, va, device, seed * 100 + k, epochs)
            pred = (prob >= 0.5).astype(int)
            rows.append({"seed": seed, "fold": k, "acc": accuracy_score(y[va], pred), "f1": f1_score(y[va], pred, zero_division=0),
                         "auc": roc_auc_score(y[va], prob), "bad2good": int(((y[va] == 0) & (pred == 1)).sum())})
            preds += [{"seed": seed, "fold": k, "path": df.path[i], "group": groups[i], "label": y[i], "prob_good": p} for i, p in zip(va, prob)]
            r = rows[-1]
            print(f"  seed {seed} fold {k}: acc {r['acc']:.3f} auc {r['auc']:.3f} 불량통과 {r['bad2good']}  ({time.time()-t0:.0f}s)")
    fdf, pdf = pd.DataFrame(rows), pd.DataFrame(preds)
    fdf.to_csv(os.path.join(out, "folds.csv"), index=False)
    pdf.to_csv(os.path.join(out, "preds.csv"), index=False)
    col = [accuracy_score(g.label, g.p >= 0.5) for _, d in pdf.groupby("seed")
           for g in [d.groupby("group").agg(label=("label", "first"), p=("prob_good", "mean"))]]
    # 판정 보류 구간(0.35~0.65) 적용 시: 자동 판정 비율·정확도·불량 통과
    p, yy = pdf.prob_good.values, pdf.label.values
    dec = (p < 0.35) | (p >= 0.65)
    n = len(fdf)
    ci = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    summ = {"name": tag, "hypothesis": e["hypothesis"], "params": None, "receptive_field_px": None, "runs": n,
            "acc": fdf.acc.mean(), "acc_ci": ci(fdf.acc), "auc": fdf.auc.mean(), "auc_ci": ci(fdf.auc), "f1": fdf.f1.mean(),
            "bad2good_per_seed": fdf.bad2good.sum() / len(seeds), "colony_acc": float(np.mean(col)),
            "minutes": (time.time() - t0) / 60, "config": "lab_p2.py",
            "band_auto_rate": float(dec.mean()), "band_auto_acc": float(((p[dec] >= 0.5).astype(int) == yy[dec]).mean()) if dec.any() else float("nan"),
            "band_bad2good_per_seed": float(((yy == 0) & (p >= 0.65)).sum() / len(seeds))}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2, default=float)
    reg = os.path.join(L.OUT_ROOT, "registry.csv")
    row = pd.DataFrame([summ])
    if os.path.exists(reg):
        row = pd.concat([pd.read_csv(reg), row], ignore_index=True)
    row.to_csv(reg, index=False)
    print(f"  ■ acc {summ['acc']:.3f} ± {summ['acc_ci']:.3f} (95% CI) | AUC {summ['auc']:.3f} ± {summ['auc_ci']:.3f} | "
          f"콜로니 {summ['colony_acc']:.3f} | 불량통과 {summ['bad2good_per_seed']:.1f}/seed | {summ['minutes']:.1f}분")
    print(f"  ■ 보류 구간 0.35~0.65: 자동 판정 {summ['band_auto_rate']*100:.0f}% | 자동 정확도 {summ['band_auto_acc']:.3f} | "
          f"불량통과 {summ['band_bad2good_per_seed']:.1f}/seed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    names = a.names or list(EXPS)
    for n in names:
        if n not in EXPS:
            print(f"  ⚠️ 알 수 없는 실험: {n} (가능: {', '.join(EXPS)})")
            continue
        try:
            run(n, a.quick)
        except Exception as ex:
            print(f"  ⚠️ {n} 실패: {ex}")


if __name__ == "__main__":
    main()
