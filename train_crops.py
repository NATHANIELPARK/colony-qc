# train_crops.py — 파트 1 실험 B: 고배율 크롭(원본 해상도)으로 콜로니 good/bad 분류
# - 콜로니 마스크 기준으로 크롭 위치 선택: interior(내부) 또는 edge(경계에 걸친 위치)
# - 학습: 이미지마다 매 epoch 무작위 크롭 N장 / 평가: 콜로니 영역 타일 전부 예측 → 평균 = 이미지 확률
# - 이미지 단위 + 그룹(콜로니) 단위 성능을 함께 보고
# 실행 예: python train_crops.py                 (group 분할, 448px, 콜로니 내부 = 실험 B)
#          python train_crops.py --region edge   (콜로니 경계 = 실험 B2)
#          python train_crops.py --crop 320 --epochs 10
import os
import sys
import time
import argparse

import numpy as np

try:
    import pandas as pd
    import torch
    import torch.nn as nn
    import torchvision.transforms.functional as TF
    from torchvision.models import resnet18, ResNet18_Weights
    from PIL import Image
    from scipy.ndimage import uniform_filter, binary_closing, binary_fill_holes, binary_opening
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

SPLITS_CSV = "data/colony/splits.csv"
CUT_Y = 840          # 스케일 바 제거
UM_PER_PX = 290 / 1280
REGIONS = {"interior": (0.6, 1.01),   # 콜로니 내부: 크롭의 60% 이상이 콜로니 (실험 B)
           "edge": (0.3, 0.7)}       # 콜로니 경계: 크롭이 콜로니와 배경에 걸침 (실험 B2)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def otsu(x):
    """numpy만으로 Otsu 임계값 계산"""
    hist, edges = np.histogram(x, bins=256)
    p = hist / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * edges[:-1])
    between = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return edges[np.argmax(between)]


def colony_mask(gray):
    """위상차 이미지: 배경은 매끈, 콜로니는 질감이 많음
    → 국소 표준편차(41px 창)의 로그값을 Otsu로 이진화 → 닫기·구멍 채우기·열기로 콜로니 덩어리 정리"""
    g = gray.astype(np.float32)
    m = uniform_filter(g, 41)
    sd = np.sqrt(np.maximum(uniform_filter(g * g, 41) - m * m, 0))
    lsd = np.log1p(sd)
    mask = lsd > otsu(lsd)
    mask = binary_closing(mask, iterations=5)
    mask = binary_fill_holes(mask)
    return binary_opening(mask, iterations=3)


def prepare(paths, crop, region="interior"):
    """이미지별: 흑백 배열(하단 제거), 콜로니 비율, 크롭 가능한 중심 좌표 목록"""
    lo, hi = REGIONS[region]
    data = []
    h = crop // 2
    for p in paths:
        g = np.asarray(Image.open(p).convert("L"))[:CUT_Y]
        mask = colony_mask(g)
        frac = uniform_filter(mask.astype(np.float32), crop)      # 각 위치를 중심으로 한 크롭의 콜로니 비율
        valid = np.zeros_like(mask)
        valid[h:g.shape[0] - h, h:g.shape[1] - h] = True
        ys, xs = np.where((frac >= lo) & (frac < hi) & valid)
        if len(ys) == 0:   # 조건을 만족하는 위치가 없음 → 목표 구간 중앙값에 가장 가까운 위치 1곳
            target = (lo + min(hi, 1.0)) / 2
            f2 = np.where(valid, -np.abs(frac - target), -9)
            y, x = np.unravel_index(np.argmax(f2), f2.shape)
            ys, xs = np.array([y]), np.array([x])
        step = max(1, len(ys) // 4000)                           # 후보 좌표는 최대 약 4000개만 보관
        data.append({"gray": g, "centers": np.stack([ys[::step], xs[::step]], 1),
                     "colony_frac": float(mask.mean())})
    return data


def to_tensor(patch, train):
    t = torch.from_numpy(np.array(patch, copy=True)).float().div(255).unsqueeze(0).repeat(3, 1, 1)
    if train:
        if np.random.rand() < 0.5:
            t = TF.hflip(t)
        if np.random.rand() < 0.5:
            t = TF.vflip(t)
        t = torch.rot90(t, int(np.random.randint(4)), dims=(1, 2))      # 정사각 크롭이라 90도 회전 가능
        t = TF.adjust_brightness(t, float(np.random.uniform(0.8, 1.2)))
        t = TF.adjust_contrast(t, float(np.random.uniform(0.8, 1.2)))
    return (t - MEAN) / STD


class TrainCrops(torch.utils.data.Dataset):
    def __init__(self, items, labels, crop, cpi):
        self.items, self.labels, self.crop, self.cpi = items, labels, crop, cpi

    def __len__(self):
        return len(self.items) * self.cpi

    def __getitem__(self, i):
        it = self.items[i // self.cpi]
        y, x = it["centers"][np.random.randint(len(it["centers"]))]
        h = self.crop // 2
        patch = it["gray"][y - h:y + h, x - h:x + h]
        return to_tensor(patch, True), int(self.labels[i // self.cpi])


def eval_tiles(it, crop):
    """평가용: 크롭 절반 간격(50% 겹침) 격자에서 콜로니 비율 조건을 만족하는 타일 전부"""
    g, h = it["gray"], crop // 2
    cset = {(int(y), int(x)) for y, x in it["centers"]}
    tiles = []
    for y in range(h, g.shape[0] - h + 1, h):
        for x in range(h, g.shape[1] - h + 1, h):
            # 격자점 근처(±crop/4)에 유효 중심이 있으면 그 타일 사용
            near = [c for c in cset if abs(c[0] - y) <= crop // 4 and abs(c[1] - x) <= crop // 4]
            if near:
                tiles.append(near[0])
    if not tiles:
        tiles = [tuple(it["centers"][len(it["centers"]) // 2])]
    return [g[y - h:y + h, x - h:x + h] for y, x in tiles]


@torch.no_grad()
def predict_image(model, it, crop, device):
    model.eval()
    x = torch.stack([to_tensor(p, False) for p in eval_tiles(it, crop)]).to(device)
    prob = torch.softmax(model(x), 1)[:, 1].cpu().numpy()
    return float(prob.mean()), len(prob)


def make_model(device):
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m.to(device)


def run_fold(df, data, col, k, args, device):
    tr = np.where(df[col] != k)[0]
    va = np.where(df[col] == k)[0]
    labels = df.label.values
    dl = torch.utils.data.DataLoader(TrainCrops([data[i] for i in tr], labels[tr], args.crop, args.cpi),
                                     batch_size=args.bs, shuffle=True, num_workers=0)
    model = make_model(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f"    epoch {ep:>2}/{args.epochs}  train loss {tot/n:.4f}")

    out = df.iloc[va][["path", "group", "label"]].copy()
    res = [predict_image(model, data[i], args.crop, device) for i in va]
    out["fold"] = k
    out["prob_good"] = [r[0] for r in res]
    out["n_tiles"] = [r[1] for r in res]
    out["colony_frac"] = [data[i]["colony_frac"] for i in va]
    out["pred"] = (out.prob_good >= 0.5).astype(int)
    y = out.label.values
    m = {"acc": accuracy_score(y, out.pred), "f1": f1_score(y, out.pred),
         "auc": roc_auc_score(y, out.prob_good) if len(set(y)) > 1 else float("nan")}
    return m, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["group", "random"], default="group")
    ap.add_argument("--crop", type=int, default=448, help="원본 해상도 크롭 한 변(px). 448px ≈ 102 µm")
    ap.add_argument("--region", choices=["interior", "edge"], default="interior", help="interior=콜로니 내부(B), edge=경계(B2)")
    ap.add_argument("--cpi", type=int, default=8, help="epoch당 이미지 1장에서 뽑는 크롭 수")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    if not os.path.exists(SPLITS_CSV):
        sys.exit(f"{SPLITS_CSV} 없음 → python make_splits.py 먼저 실행")
    df = pd.read_csv(SPLITS_CSV, dtype={"group": str})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"장치: {device} / 영역 {args.region} / 크롭 {args.crop}px (≈{args.crop*UM_PER_PX:.0f} µm), 원본 해상도 / "
          f"이미지당 {args.cpi}장/epoch / epochs {args.epochs}")

    t0 = time.time()
    data = prepare(df.path.tolist(), args.crop, args.region)
    few = sum(len(d["centers"]) == 1 for d in data)
    print(f"전처리 완료 ({time.time()-t0:.0f}s) / 콜로니 영역이 부족해 대체 위치 1곳만 쓰는 이미지 {few}장")
    os.makedirs("results", exist_ok=True)

    col = f"fold_{args.split}"
    metrics, preds = [], []
    for k in range(args.folds):
        set_seed(args.seed + k)
        t1 = time.time()
        print(f"  [fold {k}] train {np.sum(df[col] != k)}장 / val {np.sum(df[col] == k)}장")
        m, out = run_fold(df, data, col, k, args, device)
        metrics.append(m)
        preds.append(out)
        print(f"  [fold {k}] acc {m['acc']:.3f}  F1 {m['f1']:.3f}  AUC {m['auc']:.3f}  ({time.time()-t1:.0f}s)")

    mdf = pd.DataFrame(metrics)
    allp = pd.concat(preds)
    tag = f"expB_{args.split}_{args.region}_c{args.crop}_e{args.epochs}"
    allp.to_csv(f"results/{tag}_preds.csv", index=False)

    # 그룹(콜로니) 단위: 같은 그룹 사진들의 확률 평균으로 판정 — 연구자가 콜로니 전체를 보고 판정하는 방식
    g = allp.groupby("group").agg(label=("label", "first"), prob=("prob_good", "mean"))
    g_acc = accuracy_score(g.label, (g.prob >= 0.5).astype(int))
    fn = int(((allp.label == 1) & (allp.pred == 0)).sum())
    fp = int(((allp.label == 0) & (allp.pred == 1)).sum())

    line = {"exp": f"B_{args.region}_crop{args.crop}", "split": args.split, "epochs": args.epochs, "lr": args.lr, "folds": args.folds}
    for c in ["acc", "f1", "auc"]:
        line[f"{c}_mean"], line[f"{c}_std"] = mdf[c].mean(), mdf[c].std()
    line["group_acc"] = g_acc
    print(f"\n  ▶ 이미지 단위: acc {line['acc_mean']:.3f} ± {line['acc_std']:.3f} | F1 {line['f1_mean']:.3f} ± {line['f1_std']:.3f} | "
          f"AUC {line['auc_mean']:.3f} ± {line['auc_std']:.3f}")
    print(f"  ▶ 오답 방향: good→bad {fn}장 / bad→good {fp}장")
    print(f"  ▶ 콜로니(그룹) 단위 정확도: {g_acc:.3f} ({len(g)}개 그룹, 사진 확률 평균으로 판정)")

    out = "results/summary.csv"
    new = pd.DataFrame([line])
    if os.path.exists(out):
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"\n저장: results/{tag}_preds.csv, {out}  (총 {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
