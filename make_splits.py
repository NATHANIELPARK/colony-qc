# make_splits.py — 파트 1: 교차검증 분할표(splits.csv) 생성
# fold_group : 같은 번호(그룹)는 항상 같은 fold → 누수 없음 (본 실험)
# fold_random: 이미지 단위 무작위 → 원 논문 방식 재현 (비교용)
import os
import re
import sys
import glob

import numpy as np

try:
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/colony/H9p36"
OUT = os.path.join(os.path.dirname(DATA.rstrip("/")), "splits.csv")
K, SEED = 5, 0


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, "*.png"))):
        m = re.match(r"(\d+).*x40[a-z]*_(good|bad)\.png$", os.path.basename(f))
        if m:
            rows.append({"path": f, "group": m.group(1), "label": int(m.group(2) == "good")})
    if not rows:
        sys.exit(f"{DATA}에서 이미지를 찾지 못함")
    df = pd.DataFrame(rows)
    if len(df) != 269:
        print(f"⚠️ 이미지 수 {len(df)}장 (예상 269장)")

    df["fold_group"], df["fold_random"] = -1, -1
    sgkf = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(sgkf.split(df, df.label, df.group)):
        df.loc[va, "fold_group"] = k
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(skf.split(df, df.label)):
        df.loc[va, "fold_random"] = k

    df.to_csv(OUT, index=False)
    print(f"저장: {OUT}  (label 1=good, 0=bad)\n")

    for col in ["fold_group", "fold_random"]:
        print(f"[{col}]")
        leaks = []
        for k in range(K):
            va, tr = df[df[col] == k], df[df[col] != k]
            leak = va.group.isin(tr.group).mean()
            leaks.append(leak)
            print(f"  fold {k}: val {len(va):>3}장, good {va.label.mean()*100:4.1f}%, "
                  f"그룹 {va.group.nunique():>2}개, train과 그룹 겹침 {leak*100:5.1f}%")
        print(f"  → 평균 그룹 겹침(누수) {np.mean(leaks)*100:.1f}%\n")


if __name__ == "__main__":
    main()
