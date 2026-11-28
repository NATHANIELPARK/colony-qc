# lab_p4.py — P4-lite: 고정 DINOv2 패치 토큰 위에 어텐션 MIL 헤드 (새 모델 설계 검증)
# 아이디어: 이미지 1장 = 패치 토큰들의 '가방(bag)'. 불량 신호가 일부 영역에만 있어도
#           어텐션이 그 패치에 가중치를 몰아 주면 평균 풀링보다 잘 잡을 수 있다 (Ilse et al., 2018)
# 백본은 고정(토큰을 한 번 추출해 캐시) → 학습하는 것은 작은 헤드뿐
# 프로토콜: P1·P2와 동일 (StratifiedGroupKFold 5-fold × seed 3, 같은 분할) → lab_compare.py로 p2_00_frozen과 쌍 비교
# 실행: python lab_p4.py            (전체)
#       python lab_p4.py p4_01_abmil --quick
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
    from PIL import Image
    from transformers import AutoModel
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    import lab_run as L
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e}")

REPO = "facebook/dinov2-small"
SCALES = {"global": (280, 420), "hires": (560, 840)}   # 토큰 20x30=600개 / 40x60=2400개 (패치 1개 ≈ 9.7µm / 4.8µm)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

EXPS = {
    "p4_00_meanpool": dict(
        scales=["global"], pool="mean",
        hypothesis="대조군: 패치 토큰 평균 + 선형 헤드를 경사하강으로 학습 → p2_00(로지스틱 회귀)과 비슷",
        rationale="어텐션의 효과만 분리하려면 '학습 방식은 같고 풀링만 평균'인 통제 조건이 필요"),
    "p4_01_abmil": dict(
        scales=["global"], pool="attn",
        hypothesis="어텐션 MIL 풀링은 불량 영역 패치에 가중치를 몰아 평균 풀링(p4_00)보다 불량 통과가 줄어든다",
        rationale="연구자 판독: bad 콜로니 안에도 정상 영역 존재(98E), 불량 근거가 가장자리 등 일부 영역(98F) → 이미지 라벨만 있고 영역 라벨은 없는 MIL 문제 (Ilse et al., 2018)"),
    "p4_02_abmil_gated": dict(
        scales=["global"], pool="gated",
        hypothesis="게이트 어텐션은 기본 어텐션(p4_01)과 차이 없음",
        rationale="Ilse et al. 2018의 두 변형 비교 — 표본 55개에서는 추가 파라미터의 이득이 작을 것"),
    "p4_03_abmil_hires": dict(
        scales=["hires"], pool="attn",
        hypothesis="2배 해상도 토큰(패치 ≈ 4.8µm, 2,400개)에 어텐션을 걸면 미세 구조(세포 간 접착, 세포 내 점)를 골라내 p4_01보다 개선",
        rationale="연구자 판독의 근거가 미세 구조(98C tight junction, 98D 세포 내 검은 점) / 평균을 내면 사라지지만 어텐션은 선택 가능"),
    "p4_04_abmil_2scale": dict(
        scales=["global", "hires"], pool="attn",
        hypothesis="저배율·고배율 토큰을 각각 어텐션 풀링해 결합하면 단일 스케일보다 좋다",
        rationale="연구자 판정 방식: 경계·confluency는 저배율, 세포 상태는 고배율로 함께 본다 / 실험 B·B2: 불량 유형마다 보이는 스케일이 다름"),
}


@torch.no_grad()
def tokens(df, scale, device):
    """이미지별 패치 토큰 (N, T, 384) float16 캐시"""
    os.makedirs("results/lab/feats", exist_ok=True)
    hw = SCALES[scale]
    path = f"results/lab/feats/dinov2s_tokens_{hw[0]}x{hw[1]}.npy"
    if os.path.exists(path):
        t = np.load(path, mmap_mode="r")
        if len(t) == len(df):
            return np.asarray(t)
    print(f"  토큰 추출 중: {scale} {hw} …")
    m = AutoModel.from_pretrained(REPO).eval().to(device)
    out = []
    for i in range(0, len(df), 8):
        g = np.stack([np.asarray(Image.open(p).convert("L").crop((0, 0, 1280, L.CUT_Y)).resize((hw[1], hw[0]), Image.BILINEAR))
                      for p in df.path[i:i + 8]])
        x = torch.from_numpy(g).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
        x = ((x - MEAN) / STD).to(device)
        with torch.autocast("cuda", enabled=device == "cuda"):
            h = m(pixel_values=x).last_hidden_state[:, 1:]
        out.append(h.float().cpu().numpy().astype(np.float16))
    t = np.concatenate(out)
    np.save(path, t)
    return t


class Pool(nn.Module):
    def __init__(self, d, kind, hid=128):
        super().__init__()
        self.kind = kind
        if kind == "attn":
            self.a = nn.Sequential(nn.Linear(d, hid), nn.Tanh(), nn.Linear(hid, 1))
        elif kind == "gated":
            self.v, self.u, self.w = nn.Linear(d, hid), nn.Linear(d, hid), nn.Linear(hid, 1)

    def forward(self, x):                        # x: (B, T, d)
        if self.kind == "mean":
            return x.mean(1), None
        s = self.a(x) if self.kind == "attn" else self.w(torch.tanh(self.v(x)) * torch.sigmoid(self.u(x)))
        w = torch.softmax(s, 1)                  # 패치별 가중치 (합 = 1)
        return (w * x).sum(1), w.squeeze(-1)


class MILHead(nn.Module):
    def __init__(self, d, n_scales, kind, drop=0.25):
        super().__init__()
        self.pools = nn.ModuleList([Pool(d, kind) for _ in range(n_scales)])
        self.cls = nn.Sequential(nn.Dropout(drop), nn.Linear(d * n_scales, 2))

    def forward(self, bags):
        return self.cls(torch.cat([p(b)[0] for p, b in zip(self.pools, bags)], 1))


def fold(e, T, y, tr, va, device, seed, epochs, keep=0.5):
    torch.manual_seed(seed)
    np.random.seed(seed)
    bags_tr, bags_va = [], []
    for t in T:      # 스케일별 표준화 (통계는 학습 fold에서만)
        a = torch.from_numpy(t[tr].astype(np.float32))
        mu, sd = a.mean((0, 1), keepdim=True), a.std((0, 1), keepdim=True) + 1e-6
        bags_tr.append(((a - mu) / sd).to(device))
        bags_va.append(((torch.from_numpy(t[va].astype(np.float32)) - mu) / sd).to(device))
    ytr = torch.from_numpy(y[tr]).long().to(device)
    net = MILHead(T[0].shape[-1], len(T), e["pool"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(tr), device=device)
        for i in range(0, len(tr), 16):
            idx = perm[i:i + 16]
            if len(idx) < 2:
                continue
            xb = []
            for b in bags_tr:   # 증강: 매번 토큰의 절반만 무작위로 사용 (가방 부분 추출)
                sel = torch.randperm(b.shape[1], device=device)[: max(1, int(b.shape[1] * keep))]
                xb.append(b[idx][:, sel])
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb), ytr[idx])
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        prob = torch.cat([torch.softmax(net([b[i:i + 32] for b in bags_va]), 1)[:, 1] for i in range(0, len(va), 32)]).cpu().numpy()
    return prob


def run(name, quick=False):
    e = EXPS[name]
    tag = name + ("_quick" if quick else "")
    out = os.path.join(L.OUT_ROOT, tag)
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(L.SPLITS_CSV, dtype={"group": str})
    y, groups = df.label.values, df.group.values
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n▶ {tag}\n  가설: {e['hypothesis']}\n  근거: {e['rationale']}")
    t0 = time.time()
    T = [tokens(df, s, device) for s in e["scales"]]
    n_par = sum(p.numel() for p in MILHead(T[0].shape[-1], len(T), e["pool"]).parameters())
    print(f"  헤드 파라미터 {n_par:,}개 | 토큰 수 " + " + ".join(str(t.shape[1]) for t in T))
    seeds = [0] if quick else [0, 1, 2]
    epochs = 3 if quick else 50
    rows, preds = [], []
    for seed in seeds:
        sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for k, (tr, va) in enumerate(sg.split(np.zeros(len(y)), y, groups)):
            if quick and k > 0:
                break
            prob = fold(e, T, y, tr, va, device, seed * 100 + k, epochs)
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
    p, yy = pdf.prob_good.values, pdf.label.values
    dec = (p < 0.35) | (p >= 0.65)
    n = len(fdf)
    ci = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    summ = {"name": tag, "hypothesis": e["hypothesis"], "params": n_par, "receptive_field_px": None, "runs": n,
            "acc": fdf.acc.mean(), "acc_ci": ci(fdf.acc), "auc": fdf.auc.mean(), "auc_ci": ci(fdf.auc), "f1": fdf.f1.mean(),
            "bad2good_per_seed": fdf.bad2good.sum() / len(seeds), "colony_acc": float(np.mean(col)),
            "minutes": (time.time() - t0) / 60, "config": "lab_p4.py",
            "band_auto_rate": float(dec.mean()),
            "band_auto_acc": float(((p[dec] >= 0.5).astype(int) == yy[dec]).mean()) if dec.any() else float("nan"),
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
    for n in a.names or list(EXPS):
        if n not in EXPS:
            print(f"  ⚠️ 알 수 없는 실험: {n} (가능: {', '.join(EXPS)})")
            continue
        try:
            run(n, a.quick)
        except Exception as ex:
            print(f"  ⚠️ {n} 실패: {ex}")


if __name__ == "__main__":
    main()
