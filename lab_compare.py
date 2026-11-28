# lab_compare.py — 기준 실험 대비 쌍 비교 (같은 seed·fold끼리 차이 → 평균과 95% 신뢰구간)
# 실행: python lab_compare.py p1_00_baseline p1_01_depth2 p1_01_depth4 ...
import os
import sys

import numpy as np

try:
    import pandas as pd
    from scipy import stats
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

ROOT = "results/lab"


def load(name):
    p = os.path.join(ROOT, name, "folds.csv")
    if not os.path.exists(p):
        sys.exit(f"{p} 없음")
    return pd.read_csv(p)


def main():
    if len(sys.argv) < 3:
        sys.exit("사용법: python lab_compare.py <기준실험> <비교실험1> [비교실험2 ...]")
    base = load(sys.argv[1])
    print(f"기준: {sys.argv[1]}  acc {base.acc.mean():.3f} | AUC {base.auc.mean():.3f}")
    print(f"{'실험':<28}{'Δacc':>9}{'95% CI':>20}{'ΔAUC':>9}{'95% CI':>20}  판정")
    for name in sys.argv[2:]:
        d = load(name).merge(base, on=["seed", "fold"], suffixes=("", "_b"))
        row = f"{name:<28}"
        verdict = []
        for m in ["acc", "auc"]:
            diff = (d[m] - d[m + "_b"]).dropna().values
            mean = diff.mean()
            half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
            row += f"{mean:>+9.3f}  [{mean-half:+.3f}, {mean+half:+.3f}]"
            verdict.append("↑" if mean - half > 0 else "↓" if mean + half < 0 else "=")
        print(row + "  " + "/".join(verdict) + "  (acc/AUC: ↑개선 ↓악화 =차이 없음)")


if __name__ == "__main__":
    main()
