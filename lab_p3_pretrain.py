# lab_p3_pretrain.py — P3a: 라벨 없는 iPSC 위상차 이미지(NIST)로 CNN 자기지도 사전학습 (SimCLR, Chen et al. 2020)
# 원리: 같은 영역을 두 번 다르게 변형(크롭·뒤집기·회전·흐림·노이즈)한 두 장은 '같은 것'으로,
#       배치 안의 다른 영역들은 '다른 것'으로 구분하도록 학습 → 라벨 없이 세포·콜로니 형태 특징을 배움
# 데이터: data/nist/training_{low,medium,high}/img_phase.tif (15104² px × 3장), 콜로니 영역(img_fg) 위주로 크롭
# 출력: models/p3a_simclr_step{N}.pt (특징 추출부 가중치) — lab_run.py의 pretrain.init으로 불러 씀
# 실행: python lab_p3_pretrain.py                 (기본 15,000 step)
#       python lab_p3_pretrain.py --steps 200 --quick   (동작 확인)
import os
import sys
import time
import argparse

import numpy as np

try:
    import tifffile
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from lab_models import ConfigCNN
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e} → pip install tifffile imagecodecs")

ROOT = "data/nist"
SETS = ["training_low", "training_medium", "training_high"]
BASE = 256          # 기준 영역 크기(px). 여기서 두 개의 서로 다른 크롭(view)을 만든다
VIEW = 192          # 모델 입력 크기
ARCH = dict(in_ch=1, depth=5, width=16, kernel=3, norm="bn", act="relu", down="max", head_pool="gap")   # P1 최선 구조(p1_17)


def load(sets):
    imgs, cands = [], []
    for s in sets:
        p = os.path.join(ROOT, s)
        try:
            ph = tifffile.imread(os.path.join(p, "img_phase.tif"))
            fg = tifffile.imread(os.path.join(p, "img_fg.tif")) > 0
        except Exception as e:
            sys.exit(f"{p} 읽기 실패: {e}")
        # 64px 격자 중 '기준 영역 안 콜로니 비율 ≥ 15%'인 위치만 후보로 (빈 배경만 보는 것을 방지)
        g = 64
        H, W = fg.shape[0] // g, fg.shape[1] // g
        cell = fg[:H * g, :W * g].reshape(H, g, W, g).mean((1, 3))
        k = BASE // g
        c = np.cumsum(np.cumsum(np.pad(cell, ((1, 0), (1, 0))), 0), 1)
        frac = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
        ys, xs = np.where(frac >= 0.15)
        imgs.append(torch.from_numpy(ph))
        cands.append(np.stack([ys * g, xs * g], 1))
        print(f"  {s}: {ph.shape}, 콜로니 비율 {fg.mean()*100:.1f}%, 후보 위치 {len(ys):,}개")
    return imgs, cands


def sample_base(imgs, cands, n, device):
    """기준 영역 n개 (n,1,BASE,BASE) 0~1"""
    out = []
    for _ in range(n):
        i = np.random.randint(len(imgs))
        y, x = cands[i][np.random.randint(len(cands[i]))]
        y = min(max(y + np.random.randint(-32, 33), 0), imgs[i].shape[0] - BASE)
        x = min(max(x + np.random.randint(-32, 33), 0), imgs[i].shape[1] - BASE)
        out.append(imgs[i][y:y + BASE, x:x + BASE])
    return torch.stack(out).to(device).float().div(255).unsqueeze(1)


def make_view(x):
    """기준 영역 → 무작위 크롭(면적 35~100%, 배율 차이 흡수)·뒤집기·90도 회전·밝기/대비·흐림·노이즈 → 이미지별 표준화"""
    B = x.shape[0]
    out = torch.empty(B, 1, VIEW, VIEW, device=x.device)
    for i in range(B):
        s = int(BASE * np.sqrt(np.random.uniform(0.35, 1.0)))
        y, xx = np.random.randint(0, BASE - s + 1), np.random.randint(0, BASE - s + 1)
        out[i] = F.interpolate(x[i:i + 1, :, y:y + s, xx:xx + s], size=(VIEW, VIEW), mode="bilinear", align_corners=False)[0]
    m = torch.rand(B, device=x.device) < 0.5
    out[m] = out[m].flip(-1)
    m = torch.rand(B, device=x.device) < 0.5
    out[m] = out[m].flip(-2)
    out = torch.rot90(out, int(np.random.randint(4)), dims=(2, 3))
    mu = out.mean(dim=(2, 3), keepdim=True)
    out = (out - mu) * (1 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.8) + mu * (1 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.6)
    if np.random.rand() < 0.5:   # 초점 차이 흉내
        out = F.avg_pool2d(F.pad(out, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    out = out + torch.randn_like(out) * 0.03
    return (out - out.mean(dim=(1, 2, 3), keepdim=True)) / (out.std(dim=(1, 2, 3), keepdim=True) + 1e-6)


class SimCLR(nn.Module):
    def __init__(self):
        super().__init__()
        net = ConfigCNN(**ARCH)
        self.features = net.features
        d = net.head[-1].in_features
        self.proj = nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.ReLU(inplace=True), nn.Linear(d, 128))

    def forward(self, x):
        return F.normalize(self.proj(self.features(x).mean((2, 3))), dim=1)


def nt_xent(z1, z2, tau=0.2):
    z = torch.cat([z1, z2]).float()
    sim = z @ z.t() / tau
    sim.fill_diagonal_(-1e9)
    n = z1.shape[0]
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)   # 짝이 되는 view의 위치
    return F.cross_entropy(sim, target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--quick", action="store_true", help="training_low만 사용")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    print(f"장치: {device} / steps {a.steps} / batch {a.bs} (step당 view {a.bs*2}장)")
    imgs, cands = load(SETS[:1] if a.quick else SETS)
    model = SimCLR().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = min(500, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, a.steps - warm))))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    os.makedirs("models", exist_ok=True)
    t0, run = time.time(), 0.0
    chance = np.log(2 * a.bs - 1)
    print(f"  참고: 아무것도 못 배운 상태의 loss ≈ {chance:.2f} (낮아질수록 두 view를 잘 짝지음)")
    for step in range(1, a.steps + 1):
        base = sample_base(imgs, cands, a.bs, device)
        v1, v2 = make_view(base), make_view(base)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp):
            z1, z2 = model(v1), model(v2)
        loss = nt_xent(z1, z2)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
        if step % 250 == 0 or step == 1 or step == a.steps:
            el = time.time() - t0
            print(f"  step {step:>6}/{a.steps}  loss {run:.3f}  ({el/60:.1f}분 경과, 남은 시간 약 {el/step*(a.steps-step)/60:.0f}분)")
        if step % a.save_every == 0 or step == a.steps:
            path = f"models/p3a_simclr_step{step}.pt"
            torch.save({"features": model.features.state_dict(), "arch": ARCH, "step": step, "loss": run}, path)
            print(f"  저장: {path}")


if __name__ == "__main__":
    main()
