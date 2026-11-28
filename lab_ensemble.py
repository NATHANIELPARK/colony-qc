# lab_ensemble.py — 이미 끝난 실험들의 예측 확률을 평균(앙상블)했을 때의 성능 (추가 학습 없음)
# 같은 seed·fold·이미지끼리 확률을 평균 → 첫 번째 실험 대비 쌍 비교
# 실행: python lab_ensemble.py p2_00_frozen p3_02_simclr_ft_lowlr
import os
import sys

import numpy as np

try:
    import pandas as pd
    from scipy import stats
    from sklearn.metrics import accuracy_score, roc_auc_score
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

ROOT = "results/lab"


def metrics(d, col):
    rows = []
    for (s, k), g in d.groupby(["seed", "fold"]):
        p, y = g[col].values, g.label.values
        rows.append({"seed": s, "fold": k, "acc": accuracy_score(y, p >= 0.5), "auc": roc_auc_score(y, p),
                     "b2g": int(((y == 0) & (p >= 0.5)).sum())})
    f = pd.DataFrame(rows)
    colony = np.mean([accuracy_score(c.label, c.p >= 0.5) for _, g in d.groupby("seed")
                      for c in [g.groupby("group").agg(label=("label", "first"), p=(col, "mean"))]])
    p, y = d[col].values, d.label.values
    dec = (p < 0.35) | (p >= 0.65)
    ns = d.seed.nunique()
    return f, {"acc": f.acc.mean(), "auc": f.auc.mean(), "colony": colony, "b2g": f.b2g.sum() / ns,
               "auto": dec.mean(), "auto_acc": ((p[dec] >= 0.5).astype(int) == y[dec]).mean(), "band_b2g": ((y == 0) & (p >= 0.65)).sum() / ns}


def main():
    names = sys.argv[1:]
    if len(names) < 2:
        sys.exit("사용법: python lab_ensemble.py <실험1> <실험2> [실험3 ...]")
    d = None
    for n in names:
        p = os.path.join(ROOT, n, "preds.csv")
        if not os.path.exists(p):
            sys.exit(f"{p} 없음")
        x = pd.read_csv(p, dtype={"group": str})[["seed", "fold", "path", "group", "label", "prob_good"]].rename(columns={"prob_good": n})
        d = x if d is None else d.merge(x[["seed", "fold", "path", n]], on=["seed", "fold", "path"])
    d["ensemble"] = d[names].mean(axis=1)
    print(f"{'모델':<26}{'Acc':>7}{'AUC':>7}{'콜로니':>7}{'불량통과':>8} | 보류 0.35~0.65: {'자동':>5}{'정확도':>7}{'불량통과':>8}")
    res = {}
    for c in names + ["ensemble"]:
        f, m = metrics(d, c)
        res[c] = f
        print(f"{c:<26}{m['acc']:>7.3f}{m['auc']:>7.3f}{m['colony']:>9.3f}{m['b2g']:>10.1f} | {'':<15}{m['auto']*100:>5.0f}%{m['auto_acc']:>9.3f}{m['band_b2g']:>10.1f}")
    print("\n[앙상블 vs 각 모델] 쌍 비교 (차이 평균 [95% CI])")
    for n in names:
        out = []
        for mname in ["acc", "auc"]:
            diff = res["ensemble"][mname].values - res[n][mname].values
            h = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            v = "↑" if diff.mean() - h > 0 else "↓" if diff.mean() + h < 0 else "="
            out.append(f"Δ{mname} {diff.mean():+.3f} [{diff.mean()-h:+.3f}, {diff.mean()+h:+.3f}] {v}")
        print(f"  vs {n:<24} " + " | ".join(out))
    print(f"\n모델 간 예측 확률 상관: {d[names].corr().iloc[0, 1]:.3f} (낮을수록 서로 다른 실수를 함 → 앙상블 이득 가능)")


if __name__ == "__main__":
    main()
