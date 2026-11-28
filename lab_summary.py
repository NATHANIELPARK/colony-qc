# lab_summary.py — registry.csv 중복 정리(같은 이름은 마지막 기록만) + 요약표 출력
# 실행: python lab_summary.py            (전체)
#       python lab_summary.py p1_        (이름이 p1_로 시작하는 실험만)
import sys

try:
    import pandas as pd
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

REG = "results/lab/registry.csv"


def main():
    try:
        r = pd.read_csv(REG)
    except FileNotFoundError:
        sys.exit(f"{REG} 없음")
    r = r.drop_duplicates("name", keep="last")
    r.to_csv(REG, index=False)
    r = r[~r.name.str.endswith("_quick")]
    if len(sys.argv) > 1:
        r = r[r.name.str.startswith(sys.argv[1])]
    cols = ["name", "params", "receptive_field_px", "acc", "acc_ci", "auc", "auc_ci", "colony_acc", "bad2good_per_seed", "minutes"]
    print(r[cols].sort_values("auc", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
