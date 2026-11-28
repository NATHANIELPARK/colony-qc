# colony_unet.py — 콜로니 찾기를 규칙에서 학습 모델(U-Net)로 바꾸는 실험 (자가 학습)
# 배경: 규칙 기반 찾기(colony_lowmag.py)는 HLA#1 TIFF에서는 잘 되지만 JPG로 저장된 다른 세포주 사진에서 대부분 실패했다.
# 방법: ① TIFF 원본에 규칙 기반 찾기를 돌려 얻은 콜로니 영역을 '임시 정답'으로 삼고
#       ② 학습 때 JPG 압축·밝기·대비·감마·흐림·잡음·조명 기울기를 무작위로 섞어
#       ③ 사진 형식과 촬영 조건이 달라져도 같은 영역을 찾도록 작은 U-Net을 학습
# 검증: 학습에 쓰지 않은 passage(P21, P24)에서 ㉠ 원본 ㉡ 같은 사진을 JPG(품질 40)로 바꾼 것 — 임시 정답과의 Dice. 규칙 기반과 나란히 비교
# 실행:  python colony_unet.py train --data "<HLA#1 Epi B3W1 iPSC 폴더>" [--steps 3000]
#        python colony_unet.py apply --images "<사진 폴더>" --mag 10        (JPG 등 메타데이터 없는 사진은 --mag 4 또는 10 필요)
import os
import io
import re
import sys
import glob
import time
import json
import argparse

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from scipy import ndimage as ndi
    import colony_lowmag as C
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e}")

HOLDOUT = (21, 24)
CROP = 192
MODEL = "models/colony_unet.pt"
REF_DIAM, TEX_FLOOR, TEX_REL = 150.0, 3.0, 0.70   # 기준 콜로니 최소 지름(µm), 질감 하한(배), 기준 콜로니 대비 비율
MIN_TEXTURE = 5.3               # 배경 대비 질감이 이 배수보다 약한 영역은 콜로니로 보지 않음


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, w=16):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = block(1, w), block(w, w * 2), block(w * 2, w * 4), block(w * 4, w * 8)
        self.u3, self.d3 = nn.ConvTranspose2d(w * 8, w * 4, 2, 2), block(w * 8, w * 4)
        self.u2, self.d2 = nn.ConvTranspose2d(w * 4, w * 2, 2, 2), block(w * 4, w * 2)
        self.u1, self.d1 = nn.ConvTranspose2d(w * 2, w, 2, 2), block(w * 2, w)
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        return self.out(self.d1(torch.cat([self.u1(d2), e1], 1)))


def norm(a):
    """사진(또는 조각)마다 평균 0, 표준편차 1로 맞춤 → 밝기·대비 차이 상쇄"""
    return (a - a.mean()) / (a.std() + 1e-6)


def jpeg(a, q):
    buf = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(q))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())), dtype=np.float32)


def augment(x, y, rng):
    """x: 0~255 흑백 조각, y: 정답 마스크. 형식·촬영 조건 변화를 흉내"""
    k = int(rng.integers(4))
    x, y = np.rot90(x, k).copy(), np.rot90(y, k).copy()
    if rng.random() < 0.5:
        x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
    m = x.mean()
    x = (x - m) * rng.uniform(0.5, 1.6) + m * rng.uniform(0.6, 1.5)             # 대비, 밝기
    if rng.random() < 0.5:
        x = 255 * (np.clip(x, 0, 255) / 255) ** rng.uniform(0.6, 1.6)            # 감마
    if rng.random() < 0.5:                                                       # 조명 기울기(한쪽이 밝은 사진)
        gy, gx = np.mgrid[0:x.shape[0], 0:x.shape[1]].astype(np.float32)
        x = x + rng.uniform(-40, 40) * (gx / x.shape[1] - 0.5) + rng.uniform(-40, 40) * (gy / x.shape[0] - 0.5)
    if rng.random() < 0.3:
        x = ndi.gaussian_filter(x, rng.uniform(0.4, 1.2))                        # 초점 흐림
    if rng.random() < 0.5:
        x = x + rng.normal(0, rng.uniform(1, 6), x.shape)                        # 센서 잡음
    if rng.random() < 0.6:
        x = jpeg(x, rng.uniform(25, 90))                                         # JPG 압축
    return np.clip(x, 0, 255).astype(np.float32), y


def passage_of(path):
    m = re.search(r"[Pp](\d+)[\\/]", path.replace("\\", "/") + "/")
    return int(m[1]) if m else -1


def build(data_dir):
    """TIFF마다 (표준 배율 흑백, 규칙 기반 임시 정답, passage)"""
    out = []
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.tif"), recursive=True))
    if not files:
        sys.exit(f"{data_dir} 에서 TIFF를 찾지 못함")
    for f in files:
        try:
            o = C.analyze(f)
        except Exception as e:
            print(f"  건너뜀 {os.path.basename(f)}: {e}")
            continue
        gs = o["gs"]
        lab, _ = ndi.label(o["mask"])
        keep = np.zeros_like(o["mask"])
        for c in o["colonies"]:                              # 오검출 필터를 통과한 콜로니만 정답으로
            l = lab[int(round(c["cy"])), int(round(c["cx"]))]
            if l:
                keep |= lab == l
        g8 = np.clip((gs - gs.min()) / (np.ptp(gs) + 1e-6) * 255, 0, 255).astype(np.float32)
        out.append({"x": g8, "y": keep.astype(np.float32), "P": passage_of(f), "f": f, "cover": float(keep.mean())})
    return out


@torch.no_grad()
def predict(model, g8, device):
    """표준 배율 흑백(0~255) → 콜로니 확률 지도"""
    H, W = g8.shape
    ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
    x = torch.from_numpy(np.pad(norm(g8), ((0, ph), (0, pw)), mode="reflect")[None, None]).float().to(device)
    return torch.sigmoid(model(x))[0, 0, :H, :W].cpu().numpy()


def dice(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum() + 1e-6))


def evaluate(model, items, device):
    """학습에 안 쓴 사진: 원본과 JPG 변환본에서 U-Net과 규칙 기반을 임시 정답(원본에서 구한 영역)과 비교"""
    r = {"unet_orig": [], "unet_jpg": [], "rule_jpg": [], "rule_jpg_fail": 0}
    for it in items:
        y = it["y"] > 0.5
        if y.sum() == 0:
            continue
        xj = jpeg(it["x"], 40)
        r["unet_orig"].append(dice(predict(model, it["x"], device) > 0.5, y))
        r["unet_jpg"].append(dice(predict(model, xj, device) > 0.5, y))
        mr = C.segment(xj)
        r["rule_jpg"].append(dice(mr, y))
        r["rule_jpg_fail"] += int(mr.mean() > 0.8 or mr.sum() == 0)
    return r


def train(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    print(f"장치 {device} | 임시 정답 만드는 중...")
    items = build(a.data)
    tr = [it for it in items if it["P"] not in HOLDOUT]
    va = [it for it in items if it["P"] in HOLDOUT]
    print(f"  학습 {len(tr)}장 / 검증 {len(va)}장 (passage {HOLDOUT}) | 콜로니 면적 비율 평균 {np.mean([it['cover'] for it in items]):.3f}")
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.steps, pct_start=0.05)
    t0, run = time.time(), 0.0
    for step in range(1, a.steps + 1):
        model.train()
        xs, ys = [], []
        for _ in range(a.bs):
            it = tr[rng.integers(len(tr))]
            H, W = it["x"].shape
            if rng.random() < 0.6 and it["y"].sum() > 0:             # 콜로니가 들어간 조각을 더 자주
                py, px = np.argwhere(it["y"] > 0)[rng.integers(int(it["y"].sum()))]
                y0 = int(np.clip(py - rng.integers(CROP), 0, H - CROP))
                x0 = int(np.clip(px - rng.integers(CROP), 0, W - CROP))
            else:
                y0, x0 = int(rng.integers(H - CROP + 1)), int(rng.integers(W - CROP + 1))
            x, y = augment(it["x"][y0:y0 + CROP, x0:x0 + CROP], it["y"][y0:y0 + CROP, x0:x0 + CROP], rng)
            xs.append(norm(x))
            ys.append(y)
        x = torch.from_numpy(np.stack(xs)[:, None]).float().to(device)
        y = torch.from_numpy(np.stack(ys)[:, None]).float().to(device)
        logit = model(x)
        p = torch.sigmoid(logit)
        loss = F.binary_cross_entropy_with_logits(logit, y) + 1 - ((2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run = loss.item() if step == 1 else 0.97 * run + 0.03 * loss.item()
        if step % max(1, a.steps // 6) == 0 or step == a.steps:
            r = evaluate(model, va, device)
            el = time.time() - t0
            print(f"  step {step:>5}/{a.steps} loss {run:.3f} | 검증 Dice — U-Net 원본 {np.mean(r['unet_orig']):.3f} · U-Net JPG {np.mean(r['unet_jpg']):.3f} · 규칙 JPG {np.mean(r['rule_jpg']):.3f} "
                  f"(규칙 완전 실패 {r['rule_jpg_fail']}/{len(r['rule_jpg'])}) ({el/60:.1f}분)")
    os.makedirs("models", exist_ok=True)
    torch.save({"model": model.state_dict(), "steps": a.steps, "eval": {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in r.items()}}, MODEL)
    print(f"저장: {MODEL}")


def load_model(device):
    if not os.path.exists(MODEL):
        sys.exit(f"{MODEL} 없음 → 먼저 train 실행")
    ck = torch.load(MODEL, map_location=device)
    m = UNet().to(device)
    m.load_state_dict(ck["model"])
    return m.eval()


def scalebar_zone(g8):
    """사진에 찍힌 스케일 바(순검정 또는 순백의 가로 막대)와 그 위 글자 영역. 콜로니 경계가 막대까지 번지는 것을 막는다"""
    H, W = g8.shape
    zone = np.zeros((H, W), bool)
    for m in (g8 <= np.percentile(g8, 0.01) + 12, g8 >= np.percentile(g8, 99.99) - 12):
        m = ndi.binary_opening(m, structure=np.ones((3, 50), bool))       # 가로로 50px(약 86µm) 이상 이어진 두께 3px 이상의 막대만 남김
        lab, n = ndi.label(m)
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if h <= 20 and w >= 5 * h:
                zone[max(0, sl[0].start - 45):min(H, sl[0].stop + 6), max(0, sl[1].start - 6):min(W, sl[1].stop + 6)] = True
    return zone


def find_colonies(path, model, device, mag=None):
    """U-Net으로 콜로니를 찾아 colony_lowmag와 같은 형식으로 반환"""
    g, um = C.load(path, mag)
    gs = C.to_scale(g, um)
    g8 = np.clip((gs - gs.min()) / (np.ptp(gs) + 1e-6) * 255, 0, 255).astype(np.float32)
    mask = predict(model, g8, device) > 0.5
    mask = ndi.binary_opening(ndi.binary_fill_holes(mask), iterations=2)
    H, W = mask.shape
    mask &= ~scalebar_zone(g8)
    mask = ndi.binary_opening(mask, iterations=2)
    cols = C.colonies(mask, scalebar_box=(W * 0.70, H * 0.84, W, H))
    # 질감 필터: 콜로니 안은 세포 경계 때문에 배경보다 질감이 훨씬 강하다. 약하면 바닥 무늬·긁힌 줄·부유물.
    # 배경 대비 배수는 사진마다 다르다(부유물이 많은 사진은 배경 질감이 높아 콜로니도 5배 안팎) → 고정 기준 대신
    # 그 사진의 큰 콜로니들을 기준으로 삼아 '큰 콜로니 질감의 70% 미만'을 제외. 큰 콜로니가 없으면 고정 기준(5.3배) 사용
    _, sd = C.segment(gs, return_texture=True)
    bg = float(np.median(sd[~mask])) if (~mask).any() else 1.0
    lab, _ = ndi.label(mask)
    for c in cols:
        x0, y0, x1, y1 = c["bbox"]
        sub = lab[y0:y1, x0:x1]
        ids, cnt = np.unique(sub[sub > 0], return_counts=True)
        c["label"] = int(ids[cnt.argmax()])
        c["contrast"] = float(np.median(sd[y0:y1, x0:x1][sub == c["label"]]) / (bg + 1e-9))
        reg = np.pad(sub == c["label"], 8)
        c["core"] = float(ndi.binary_opening(reg, iterations=8).sum() / reg.sum())      # 폭 약 55µm 미만인 가는 부분을 깎고 남는 비율
    big = [c["contrast"] for c in cols if c["diam_um"] >= REF_DIAM and c["contrast"] >= TEX_FLOOR]
    thr = max(TEX_FLOOR, TEX_REL * float(np.median(big))) if big else MIN_TEXTURE
    kept, dropped = [], 0
    for c in cols:
        if c["contrast"] < thr:
            dropped += 1
            mask[lab == c["label"]] = False
        else:
            kept.append(c)
    cols = kept
    return {"gs": gs, "mask": mask, "colonies": cols, "n_dropped": dropped, "labels": lab, "um_px": um, "confluency": float(sum(c["area_um2"] for c in cols) / (H * W * C.UM ** 2))}


def apply(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    files = sorted(f for f in glob.glob(os.path.join(a.images, "**", "*"), recursive=True) if f.lower().endswith((".tif", ".tiff", ".jpg", ".jpeg", ".png")))
    for f in files:
        n = os.path.basename(f)
        mag = a.mag or (4 if re.search(r"4x", n, re.I) else 10)
        o = find_colonies(f, model, device, None if f.lower().endswith((".tif", ".tiff")) else mag)
        print(f"{n[:60]:<60} 콜로니 {len(o['colonies']):>2} | 면적 {o['confluency']*100:5.1f}% | 지름 {[round(c['diam_um']) for c in o['colonies']][:8]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--steps", type=int, default=3000); t.add_argument("--bs", type=int, default=16)
    p = sub.add_parser("apply"); p.add_argument("--images", required=True); p.add_argument("--mag", type=int, default=None)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else apply(a)
