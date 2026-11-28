# explore_path.py — PathMNIST 데이터 탐색: 클래스 분포 확인 + 클래스별 샘플 이미지 저장
import os
import sys
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # 화면 없이 파일로만 저장 (WSL 환경용)
    import matplotlib.pyplot as plt
    from medmnist import PathMNIST, INFO
except ImportError as e:
    sys.exit(f"패키지 누락: {e} → pip install matplotlib medmnist")

ROOT = "data"
SIZE = 64          # 28 / 64 / 128 / 224 중 선택. 처음엔 64
os.makedirs(ROOT, exist_ok=True)
os.makedirs("figs", exist_ok=True)

info = INFO["pathmnist"]
labels_map = info["label"]          # {'0': 'adipose', ...}
print("과제:", info["task"])
print("클래스:", labels_map)

try:
    ds = {s: PathMNIST(split=s, download=True, size=SIZE, root=ROOT)
          for s in ["train", "val", "test"]}
except Exception as e:
    sys.exit(f"다운로드 실패: {e} → 인터넷 연결 확인 후 재실행")

# 1) split별 이미지 수, 형태
for s, d in ds.items():
    print(f"{s}: {len(d)}장, 이미지 형태 {d.imgs.shape[1:]}, 픽셀 범위 {d.imgs.min()}~{d.imgs.max()}")

# 2) 학습 데이터 클래스 분포 (불균형 여부 확인)
y = ds["train"].labels.flatten()
counts = np.bincount(y, minlength=len(labels_map))
print("\n[train 클래스 분포]")
for k, c in enumerate(counts):
    print(f"  {k} {labels_map[str(k)]:<40} {c:>6}장 ({c/len(y)*100:.1f}%)")

# 3) 클래스별 샘플 8장씩 그리드로 저장
n_per = 8
fig, axes = plt.subplots(len(labels_map), n_per, figsize=(n_per * 1.4, len(labels_map) * 1.5))
rng = np.random.default_rng(0)
for k in range(len(labels_map)):
    idx = rng.choice(np.where(y == k)[0], n_per, replace=False)
    for j, i in enumerate(idx):
        ax = axes[k, j]
        ax.imshow(ds["train"].imgs[i])
        ax.axis("off")
    axes[k, 0].set_title(labels_map[str(k)][:25], fontsize=7, loc="left")
plt.tight_layout()
out = f"figs/pathmnist_samples_{SIZE}px.png"
plt.savefig(out, dpi=150)
print(f"\n샘플 이미지 저장: {out}")
