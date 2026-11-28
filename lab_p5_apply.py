# lab_p5_apply.py — P5: 학습한 분할 모델을 H9 콜로니 이미지에 적용 → 세포 단위 지표 추출 → good/bad 판정력 평가
# 1) 이미지마다 핵·콜로니 영역 예측  2) 지표 계산(세포 수, 밀도, 핵 간 거리 등)  3) 겹쳐 그린 그림 저장(연구자 육안 검증용)
# 4) 지표만으로 로지스틱 회귀(5-fold × seed 3, 기존과 같은 분할) → results/lab/p5_00_cellfeat/ (lab_ensemble.py와 호환)
# 실행: python lab_p5_apply.py
import os
import sys
import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np

try:
    import pandas as pd
    import torch
    from PIL import Image
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    import lab_run as L
    from lab_p5_train import UNet, standardize
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e}")

HW = (288, 432)                 # H9 이미지를 이 크기로 축소해 적용 (가정: 1px ≈ 0.67µm가 NIST 10x 이미지와 비슷한 배율)
UM = 290 / HW[1]                # µm / px
NAME = "p5_00_cellfeat"
FEATS = ["confluency", "n_nuclei", "density_per_1e4um2", "nuc_area_frac_in_colony", "nuc_area_mean_um2",
         "nuc_area_cv", "nn_dist_mean_um", "nn_dist_cv", "sparse_frac"]


def features(nuc, col):
    """nuc, col: 이진 마스크 (H, W)"""
    col_area = col.sum() * UM * UM
    lab, n = ndi.label(nuc)
    f = dict.fromkeys(FEATS, 0.0)
    f["confluency"] = float(col.mean())
    if n == 0 or col_area == 0:
        return f
    areas = ndi.sum(nuc, lab, range(1, n + 1)) * UM * UM
    keep = areas >= 8                                   # 8µm² 미만은 잡음으로 제거
    cents = np.array(ndi.center_of_mass(nuc, lab, range(1, n + 1)))[keep] * UM
    areas = areas[keep]
    f["n_nuclei"] = float(len(areas))
    if len(areas) == 0:
        return f
    f["density_per_1e4um2"] = len(areas) / col_area * 1e4      # 콜로니 100×100µm당 세포 수 = 밀집도 (연구자 기준 2)
    f["nuc_area_frac_in_colony"] = float((nuc & col).sum() / max(col.sum(), 1))
    f["nuc_area_mean_um2"] = float(areas.mean())
    f["nuc_area_cv"] = float(areas.std() / (areas.mean() + 1e-6))   # 핵 크기 불균일 (이질성, 연구자 기준 5)
    if len(cents) >= 3:
        d = cKDTree(cents).query(cents, k=2)[0][:, 1]              # 가장 가까운 이웃 핵까지 거리
        f["nn_dist_mean_um"] = float(d.mean())
        f["nn_dist_cv"] = float(d.std() / (d.mean() + 1e-6))       # 간격 불균일
        f["sparse_frac"] = float((d > 1.5 * np.median(d)).mean())  # 이웃과 유난히 떨어진 세포 비율 (느슨한 영역)
    return f


def main():
    if not os.path.exists("models/p5_unet.pt"):
        sys.exit("models/p5_unet.pt 없음 → python lab_p5_train.py 먼저 실행")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load("models/p5_unet.pt", map_location=device)
    model = UNet().to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"분할 모델: NIST 검증 Dice 핵 {ck['dice'][0]:.3f} · 콜로니 {ck['dice'][1]:.3f}")

    df = pd.read_csv(L.SPLITS_CSV, dtype={"group": str})
    X = L.load_images(df, list(HW))
    rows, masks = [], []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            x = standardize(torch.from_numpy(X[i:i + 32]).float().div(255).unsqueeze(1).to(device))
            p = torch.sigmoid(model(x)).cpu().numpy() > 0.5
            for m in p:
                rows.append(features(m[0], m[1]))
                masks.append(m)
    F = pd.DataFrame(rows)
    out = os.path.join(L.OUT_ROOT, NAME)
    os.makedirs(out, exist_ok=True)
    pd.concat([df[["path", "group", "label"]], F], axis=1).to_csv(os.path.join(out, "cell_features.csv"), index=False)

    # 육안 검증용 그림: good 4장 / bad 4장, 위 = 원본, 아래 = 핵(빨강)·콜로니 경계(노랑)
    rng = np.random.default_rng(0)
    pick = list(rng.choice(np.where(df.label == 1)[0], 4, replace=False)) + list(rng.choice(np.where(df.label == 0)[0], 4, replace=False))
    fig, ax = plt.subplots(2, 8, figsize=(28, 7.5))
    for j, i in enumerate(pick):
        ax[0, j].imshow(X[i], cmap="gray")
        ax[0, j].set_title(f"{'GOOD' if df.label[i] else 'BAD'} {os.path.basename(df.path[i])}", fontsize=9)
        rgb = np.repeat(X[i][..., None], 3, 2).astype(np.float32) / 255
        nuc, col = masks[i]
        rgb[nuc] = 0.5 * rgb[nuc] + 0.5 * np.array([1, 0.1, 0.1])
        edge = col ^ ndi.binary_erosion(col, iterations=2)
        rgb[edge] = [1, 1, 0]
        ax[1, j].imshow(rgb)
        ax[1, j].set_title(f"cells {int(F.n_nuclei[i])} | density {F.density_per_1e4um2[i]:.0f} | NN {F.nn_dist_mean_um[i]:.1f}um", fontsize=9)
        ax[0, j].axis("off")
        ax[1, j].axis("off")
    plt.tight_layout()
    os.makedirs("figs", exist_ok=True)
    plt.savefig("figs/p5_overlay.png", dpi=90)

    y, groups = df.label.values, df.group.values
    print("\n[지표별 good/bad 구분력] AUC (0.5=무작위, 0.5 미만은 good일수록 작음) | 중앙값 good / bad")
    for c in FEATS:
        print(f"  {c:<26} AUC {roc_auc_score(y, F[c]):.3f} | {F[c][y == 1].median():8.2f} / {F[c][y == 0].median():8.2f}")

    Xf = F[FEATS].values
    rows, preds = [], []
    for seed in [0, 1, 2]:
        sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for k, (tr, va) in enumerate(sg.split(Xf, y, groups)):
            inner = list(GroupKFold(n_splits=4).split(Xf[tr], y[tr], groups[tr]))
            clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 2, 11), cv=inner, scoring="roc_auc",
                                                                         max_iter=5000, class_weight="balanced"))
            clf.fit(Xf[tr], y[tr])
            prob = clf.predict_proba(Xf[va])[:, 1]
            pred = (prob >= 0.5).astype(int)
            rows.append({"seed": seed, "fold": k, "acc": accuracy_score(y[va], pred), "f1": f1_score(y[va], pred, zero_division=0),
                         "auc": roc_auc_score(y[va], prob), "bad2good": int(((y[va] == 0) & (pred == 1)).sum())})
            preds += [{"seed": seed, "fold": k, "path": df.path[i], "group": groups[i], "label": y[i], "prob_good": p} for i, p in zip(va, prob)]
    fdf, pdf = pd.DataFrame(rows), pd.DataFrame(preds)
    fdf.to_csv(os.path.join(out, "folds.csv"), index=False)
    pdf.to_csv(os.path.join(out, "preds.csv"), index=False)
    col = [accuracy_score(g.label, g.p >= 0.5) for _, d in pdf.groupby("seed")
           for g in [d.groupby("group").agg(label=("label", "first"), p=("prob_good", "mean"))]]
    ci = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(len(v))
    summ = {"name": NAME, "acc": fdf.acc.mean(), "acc_ci": ci(fdf.acc), "auc": fdf.auc.mean(), "auc_ci": ci(fdf.auc),
            "colony_acc": float(np.mean(col)), "bad2good_per_seed": fdf.bad2good.sum() / 3}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2, default=float)
    print(f"\n▶ {NAME}: 세포 지표 {len(FEATS)}개 + 로지스틱 회귀")
    print(f"  ■ acc {summ['acc']:.3f} ± {summ['acc_ci']:.3f} (95% CI) | AUC {summ['auc']:.3f} ± {summ['auc_ci']:.3f} | "
          f"콜로니 {summ['colony_acc']:.3f} | 불량통과 {summ['bad2good_per_seed']:.1f}/seed")
    print(f"저장: {out}/cell_features.csv, preds.csv / figs/p5_overlay.png")


if __name__ == "__main__":
    main()
