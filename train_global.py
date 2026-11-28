# train_global.py — 파트 1 실험 A: 저배율 전체 시야로 콜로니 good/bad 분류
# - 모델: ImageNet 사전학습 ResNet18 미세조정
# - 분할: group(누수 없음) vs random(원 논문 방식) 5-fold 교차검증
# - 출력: results/expA_<split>_preds.csv (이미지별 예측), results/summary.csv (fold 평균)
# 실행 예: python train_global.py            (두 분할 모두)
#          python train_global.py --split group --epochs 15
import os
import sys
import time
import argparse

import numpy as np

try:
    import pandas as pd
    import torch
    import torch.nn as nn
    import torchvision.transforms as T
    from torchvision.models import resnet18, ResNet18_Weights
    from PIL import Image
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

SPLITS_CSV = "data/colony/splits.csv"
CUT_Y = 840            # 스케일 바(y≈851~877)와 글자 제거: 위쪽 840px만 사용
IMG_HW = (288, 432)    # 1280x840 비율(약 0.66) 유지하며 축소
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet 정규화


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_images(paths):
    """원본 1280x960 → 하단 제거(1280x840) → 축소. 269장이라 메모리에 전부 올림"""
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im = im.crop((0, 0, im.width, CUT_Y)).resize((IMG_HW[1], IMG_HW[0]), Image.BILINEAR)
        out.append(im)
    return out


class ColonyDS(torch.utils.data.Dataset):
    def __init__(self, imgs, labels, tf):
        self.imgs, self.labels, self.tf = imgs, labels, tf

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.tf(self.imgs[i]), int(self.labels[i])


def make_model(device):
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 2)   # good / bad 2클래스
    return m.to(device)


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    probs = []
    for x, _ in dl:
        p = torch.softmax(model(x.to(device)), 1)[:, 1]   # good일 확률
        probs.append(p.cpu().numpy())
    return np.concatenate(probs)


def run_fold(df, imgs, fold_col, k, args, device):
    tr_idx = np.where(df[fold_col] != k)[0]
    va_idx = np.where(df[fold_col] == k)[0]
    labels = df.label.values

    tf_train = T.Compose([
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2),   # 현미경 조명 차이 흉내
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])
    tf_eval = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    dl_tr = torch.utils.data.DataLoader(
        ColonyDS([imgs[i] for i in tr_idx], labels[tr_idx], tf_train),
        batch_size=args.bs, shuffle=True, num_workers=0)
    dl_va = torch.utils.data.DataLoader(
        ColonyDS([imgs[i] for i in va_idx], labels[va_idx], tf_eval),
        batch_size=args.bs, shuffle=False, num_workers=0)

    model = make_model(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f"    epoch {ep:>2}/{args.epochs}  train loss {tot/len(tr_idx):.4f}")

    # 검증 fold는 '시험지' → 마지막 epoch 모델로 한 번만 평가 (fold 결과로 epoch 고르지 않음)
    prob = predict(model, dl_va, device)
    pred = (prob >= 0.5).astype(int)
    y = labels[va_idx]
    m = {
        "acc": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "auc": roc_auc_score(y, prob) if len(set(y)) > 1 else float("nan"),
    }
    preds = df.iloc[va_idx][["path", "group", "label"]].copy()
    preds["fold"], preds["prob_good"], preds["pred"] = k, prob, pred
    return m, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["group", "random", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5, help="테스트용: 앞 몇 개 fold만 실행")
    args = ap.parse_args()

    if not os.path.exists(SPLITS_CSV):
        sys.exit(f"{SPLITS_CSV} 없음 → python make_splits.py 먼저 실행")
    df = pd.read_csv(SPLITS_CSV, dtype={"group": str})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"장치: {device} / 이미지 {len(df)}장 / 입력 {IMG_HW} / epochs {args.epochs}")

    t0 = time.time()
    imgs = load_images(df.path.tolist())
    print(f"이미지 로드 완료 ({time.time()-t0:.0f}s)")
    os.makedirs("results", exist_ok=True)

    splits = ["random", "group"] if args.split == "both" else [args.split]
    summary_rows = []
    for split in splits:
        col = f"fold_{split}"
        print(f"\n===== 분할: {split} =====")
        metrics, all_preds = [], []
        for k in range(args.folds):
            set_seed(args.seed + k)
            t1 = time.time()
            print(f"  [fold {k}] train {np.sum(df[col] != k)}장 / val {np.sum(df[col] == k)}장")
            m, preds = run_fold(df, imgs, col, k, args, device)
            metrics.append(m)
            all_preds.append(preds)
            print(f"  [fold {k}] acc {m['acc']:.3f}  F1 {m['f1']:.3f}  AUC {m['auc']:.3f}  ({time.time()-t1:.0f}s)")

        mdf = pd.DataFrame(metrics)
        pd.concat(all_preds).to_csv(f"results/expA_{split}_e{args.epochs}_preds.csv", index=False)
        line = {"exp": "A_global", "split": split, "epochs": args.epochs, "lr": args.lr, "folds": args.folds}
        for c in ["acc", "f1", "auc"]:
            line[f"{c}_mean"], line[f"{c}_std"] = mdf[c].mean(), mdf[c].std()
        summary_rows.append(line)
        print(f"  ▶ {split}: acc {line['acc_mean']:.3f} ± {line['acc_std']:.3f} | "
              f"F1 {line['f1_mean']:.3f} ± {line['f1_std']:.3f} | AUC {line['auc_mean']:.3f} ± {line['auc_std']:.3f}")

    out = "results/summary.csv"
    new = pd.DataFrame(summary_rows)
    if os.path.exists(out):
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"\n저장: results/expA_*_preds.csv, {out}  (총 {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
