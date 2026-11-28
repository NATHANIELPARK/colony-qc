# lab_paper_repro.py — 원 논문(Mamaeva 2022) 레시피를 '무작위 분할'과 '그룹 분할' 양쪽에서 재현
# 질문: 논문의 Acc 0.89는 같은 콜로니가 학습·검증에 섞이지 않게 나누면 얼마가 되는가?
# 레시피(논문): VGG13, 256x256 입력, 히스토그램 평활화, 증강 = 90도 회전·뒤집기·전치 + random crop
# 논문에 없는 부분(가정): BatchNorm 사용, Adam lr 1e-4, 40 epoch, batch 16, crop은 224 잘라 256으로 확대, 처음부터 학습
# 평가: 5-fold x seed 3 (15회)씩 두 번 — random(이미지 단위) / group(콜로니 그룹 단위)
#   last = 마지막 epoch 성능(우리 방식), best = 검증 성능이 가장 높았던 epoch(검증셋으로 고르는 낙관적 방식)
# v2(--v2): 1차 재현에서 마지막 epoch 성능이 불안정해(AUC 0.82인데 Acc 0.62) 두 가지를 고친 판
#   ① 학습률을 끝으로 갈수록 줄임(cosine)  ② 평가 이미지도 학습과 같은 배율로 맞춤(가운데 224 → 256)
# 실행: nohup python -u lab_paper_repro.py > paper_repro.log 2>&1 &   /   점검: python lab_paper_repro.py --quick
import os
import sys
import json
import time
import argparse

import numpy as np

try:
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy import stats
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from sklearn.metrics import accuracy_score, roc_auc_score
    import lab_run as L
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e}")

CFG = [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]   # VGG13 = conv 10개 + FC 3개


class VGG13(nn.Module):
    def __init__(self, fc=4096):
        super().__init__()
        layers, c = [], 1
        for v in CFG:
            if v == "M":
                layers.append(nn.MaxPool2d(2))
            else:
                layers += [nn.Conv2d(c, v, 3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                c = v
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(512 * 8 * 8, fc), nn.ReLU(inplace=True), nn.Dropout(0.5),
                                        nn.Linear(fc, fc), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(fc, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


def hist_eq(img):
    """히스토그램 평활화: 밝기 분포를 고르게 펴서 대비를 키움 (논문에서 가장 좋았던 전처리)"""
    h = np.bincount(img.ravel(), minlength=256)
    cdf = h.cumsum()
    lo = cdf[cdf > 0][0]
    lut = np.clip((cdf - lo) / max(cdf[-1] - lo, 1) * 255, 0, 255).astype(np.uint8)
    return lut[img]


def augment(x):
    n = x.shape[0]
    out = []
    for i in range(n):
        t = x[i]
        t = torch.rot90(t, int(torch.randint(4, (1,))), (1, 2))
        if torch.rand(1) < 0.5:
            t = t.flip(2)
        if torch.rand(1) < 0.5:
            t = t.transpose(1, 2)
        y0, x0 = int(torch.randint(33, (1,))), int(torch.randint(33, (1,)))
        out.append(t[:, y0:y0 + 224, x0:x0 + 224])
    return F.interpolate(torch.stack(out), size=256, mode="bilinear", align_corners=False)


def center_view(x):
    """평가용: 학습 때 random crop과 같은 배율이 되도록 가운데 224를 잘라 256으로 확대"""
    return F.interpolate(x[:, :, 16:240, 16:240], size=256, mode="bilinear", align_corners=False)


def run_fold(X, y, tr, va, device, seed, epochs, fc, v2=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = VGG13(fc).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    Xt, yt = torch.from_numpy(X[tr]).to(device), torch.from_numpy(y[tr]).to(device)
    Xv = torch.from_numpy(X[va]).to(device)
    if v2:
        Xv = center_view(Xv)
    steps = max(1, (len(tr) // 16)) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=steps + epochs, pct_start=0.1) if v2 else None
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best_acc, prob = 0.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), device=device)
        for i in range(0, len(perm) - 1, 16):      # 마지막에 1장만 남는 배치는 BatchNorm이 계산 못 하므로 건너뜀
            idx = perm[i:i + 16]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                loss = F.cross_entropy(model(augment(Xt[idx])), yt[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", enabled=amp):
            prob = torch.softmax(torch.cat([model(Xv[i:i + 64]) for i in range(0, len(va), 64)]).float(), 1)[:, 1].cpu().numpy()
        best_acc = max(best_acc, accuracy_score(y[va], prob >= 0.5))
    return prob, best_acc


def ci95(v):
    v = np.asarray(v)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--v2", action="store_true", help="학습률을 점점 줄이고(cosine), 평가 이미지도 학습과 같은 배율로 맞춤")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(L.SPLITS_CSV, dtype={"group": str})
    raw = L.load_images(df, [256, 256])
    X = np.stack([hist_eq(im) for im in raw]).astype(np.float32)[:, None] / 255.0
    X = (X - 0.5) / 0.5
    y, groups = df.label.values.astype(np.int64), df.group.values
    seeds, epochs, fc = ([0], 1, 64) if a.quick else ([0, 1, 2], a.epochs, 4096)
    print(f"장치: {device} / 이미지 {len(df)}장, 그룹 {len(set(groups))}개 / epoch {epochs} / VGG13 파라미터 {sum(p.numel() for p in VGG13(fc).parameters()):,}개")
    result = {}
    for mode in ["random", "group"]:
        name = f"paper_vgg13{'_v2' if a.v2 else ''}_{mode}" + ("_quick" if a.quick else "")
        out = os.path.join(L.OUT_ROOT, name)
        os.makedirs(out, exist_ok=True)
        rows, preds, t0 = [], [], time.time()
        print(f"\n▶ {name}: " + ("이미지 단위 무작위 분할 (같은 콜로니가 학습·검증에 섞일 수 있음)" if mode == "random" else "콜로니 그룹 단위 분할 (섞이지 않음)"))
        for seed in seeds:
            if mode == "random":
                splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
            else:
                splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups))
            for k, (tr, va) in enumerate(splits[:1] if a.quick else splits):
                if a.quick:
                    tr, va = tr[:32], va[:16]
                overlap = len(set(groups[va]) & set(groups[tr])) / len(set(groups[va]))
                prob, best = run_fold(X, y, tr, va, device, seed, epochs, fc, a.v2)
                pred = (prob >= 0.5).astype(int)
                auc = roc_auc_score(y[va], prob) if len(set(y[va])) > 1 else float("nan")
                rows.append({"seed": seed, "fold": k, "acc": accuracy_score(y[va], pred), "acc_best_epoch": best, "auc": auc,
                             "bad2good": int(((y[va] == 0) & (pred == 1)).sum()), "group_overlap": overlap})
                preds += [{"seed": seed, "fold": k, "path": df.path[i], "group": groups[i], "label": y[i], "prob_good": p} for i, p in zip(va, prob)]
                print(f"  seed {seed} fold {k}: acc {rows[-1]['acc']:.3f} (best epoch {best:.3f}) auc {auc:.3f} | 검증 그룹 중 학습에도 있는 비율 {overlap*100:.0f}%  ({time.time()-t0:.0f}s)")
        fdf = pd.DataFrame(rows)
        fdf.to_csv(os.path.join(out, "folds.csv"), index=False)
        pd.DataFrame(preds).to_csv(os.path.join(out, "preds.csv"), index=False)
        n = len(fdf)
        summ = {"name": name, "acc": fdf.acc.mean(), "acc_ci": ci95(fdf.acc) if n > 1 else 0.0, "acc_best_epoch": fdf.acc_best_epoch.mean(),
                "auc": fdf.auc.mean(), "bad2good_per_seed": fdf.bad2good.sum() / len(seeds), "group_overlap": fdf.group_overlap.mean(),
                "minutes": (time.time() - t0) / 60}
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump(summ, f, indent=2, default=float)
        result[mode] = (summ, fdf)
        print(f"  ■ acc {summ['acc']:.3f} ± {summ['acc_ci']:.3f} (95% CI) | best-epoch acc {summ['acc_best_epoch']:.3f} | AUC {summ['auc']:.3f} | "
              f"불량통과 {summ['bad2good_per_seed']:.1f}/seed | {summ['minutes']:.1f}분")

    r, g = result["random"][0], result["group"][0]
    print("\n===== 요약: 원 논문 레시피 (논문 보고값 Acc 0.89, 검증 54장 1회) =====")
    print(f"{'분할':<22}{'Acc(last)':>10}{'Acc(best epoch)':>17}{'AUC':>7}{'그룹 겹침':>9}")
    print(f"{'무작위 (이미지 단위)':<22}{r['acc']:>10.3f}{r['acc_best_epoch']:>17.3f}{r['auc']:>7.3f}{r['group_overlap']*100:>8.0f}%")
    print(f"{'그룹 (콜로니 단위)':<22}{g['acc']:>10.3f}{g['acc_best_epoch']:>17.3f}{g['auc']:>7.3f}{g['group_overlap']*100:>8.0f}%")
    print(f"누설 효과(무작위 − 그룹): Acc {r['acc']-g['acc']:+.3f} / AUC {r['auc']-g['auc']:+.3f}")
    print(f"검증셋으로 epoch를 고르는 효과(best − last): 무작위 {r['acc_best_epoch']-r['acc']:+.3f} / 그룹 {g['acc_best_epoch']-g['acc']:+.3f}")
    print("참고: 우리 최종 모델 p2_00 (그룹 분할) Acc 0.842 / AUC 0.937")


if __name__ == "__main__":
    main()
