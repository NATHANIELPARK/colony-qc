# lab_p5_train.py — P5: 위상차 이미지에서 '핵 위치'와 '콜로니 영역'을 찾는 분할 모델(U-Net) 학습
# 데이터: NIST iPSC 모자이크 3장 + 형광 기반 핵 마스크(img_segmented) + 콜로니 전경 마스크(img_fg)
# 검증: 각 모자이크의 오른쪽 20% 영역은 학습에 쓰지 않고 성능 측정에만 사용 (공간 분리)
# 출력: models/p5_unet.pt → lab_p5_apply.py가 H9 콜로니 이미지에 적용
# 실행: python lab_p5_train.py            (기본 6,000 step)
#       python lab_p5_train.py --steps 50 --quick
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
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

ROOT = "data/nist"
SETS = ["training_low", "training_medium", "training_high"]
CROP = 256


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """작은 U-Net (Ronneberger et al., 2015): 줄이면서 문맥을 보고, 키우면서 위치를 복원. 출력 2채널 = [핵, 콜로니 영역]"""
    def __init__(self, w=24):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = block(1, w), block(w, w * 2), block(w * 2, w * 4), block(w * 4, w * 8)
        self.u3, self.d3 = nn.ConvTranspose2d(w * 8, w * 4, 2, 2), block(w * 8, w * 4)
        self.u2, self.d2 = nn.ConvTranspose2d(w * 4, w * 2, 2, 2), block(w * 4, w * 2)
        self.u1, self.d1 = nn.ConvTranspose2d(w * 2, w, 2, 2), block(w * 2, w)
        self.out = nn.Conv2d(w, 2, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def standardize(x):
    return (x - x.mean(dim=(1, 2, 3), keepdim=True)) / (x.std(dim=(1, 2, 3), keepdim=True) + 1e-6)


def load(sets):
    data = []
    for s in sets:
        p = os.path.join(ROOT, s)
        try:
            ph = tifffile.imread(os.path.join(p, "img_phase.tif"))
            nu = tifffile.imread(os.path.join(p, "img_segmented.tif")) > 0
            fg = tifffile.imread(os.path.join(p, "img_fg.tif")) > 0
        except Exception as e:
            sys.exit(f"{p} 읽기 실패: {e}")
        g = 64
        H, W = fg.shape[0] // g, fg.shape[1] // g
        occ = fg[:H * g, :W * g].reshape(H, g, W, g).mean((1, 3))
        ys, xs = np.where(occ > 0.02)                 # 콜로니가 조금이라도 있는 격자 (빈 배경도 일부 포함되게 낮은 기준)
        split = int(W * 0.8)                          # 왼쪽 80% 학습, 오른쪽 20% 검증
        tr = np.stack([ys[xs < split - 4], xs[xs < split - 4]], 1) * g
        va = np.stack([ys[xs >= split], xs[xs >= split]], 1) * g
        data.append({"ph": torch.from_numpy(ph), "y": torch.from_numpy(np.stack([nu, fg]).astype(np.uint8)), "tr": tr, "va": va})
        print(f"  {s}: 핵 면적 {nu.mean()*100:.1f}%, 콜로니 {fg.mean()*100:.1f}%, 학습 위치 {len(tr):,} / 검증 위치 {len(va):,}")
    return data


def batch(data, n, key, device, train=True, rng=None):
    rng = rng or np.random
    xs, ys = [], []
    for _ in range(n):
        d = data[rng.randint(len(data))]
        y0, x0 = d[key][rng.randint(len(d[key]))]
        if train:
            y0, x0 = y0 + rng.randint(-32, 33), x0 + rng.randint(-32, 33)
        y0 = int(min(max(y0, 0), d["ph"].shape[0] - CROP))
        x0 = int(min(max(x0, 0), d["ph"].shape[1] - CROP))
        xs.append(d["ph"][y0:y0 + CROP, x0:x0 + CROP])
        ys.append(d["y"][:, y0:y0 + CROP, x0:x0 + CROP])
    x = torch.stack(xs).to(device).float().div(255).unsqueeze(1)
    y = torch.stack(ys).to(device).float()
    if train:   # 증강: 뒤집기·90도 회전·밝기·대비·흐림 (현미경·배율 차이에 대비)
        if rng.rand() < 0.5:
            x, y = x.flip(-1), y.flip(-1)
        if rng.rand() < 0.5:
            x, y = x.flip(-2), y.flip(-2)
        k = int(rng.randint(4))
        x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
        mu = x.mean(dim=(2, 3), keepdim=True)
        x = (x - mu) * (1 + (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.8) + mu
        if rng.rand() < 0.3:
            x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    return standardize(x), y


def dice_loss(logit, y):
    p = torch.sigmoid(logit)
    inter = (p * y).sum((2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)).mean()


@torch.no_grad()
def validate(model, data, device, n_batches=20):
    model.eval()
    rng = np.random.RandomState(0)
    inter, psum, ysum = torch.zeros(2), torch.zeros(2), torch.zeros(2)
    for _ in range(n_batches):
        x, y = batch(data, 32, "va", device, train=False, rng=rng)
        p = (torch.sigmoid(model(x)) > 0.5).float()
        inter += (p * y).sum((0, 2, 3)).cpu()
        psum += p.sum((0, 2, 3)).cpu()
        ysum += y.sum((0, 2, 3)).cpu()
    dice = (2 * inter / (psum + ysum + 1e-6)).numpy()
    iou = (inter / (psum + ysum - inter + 1e-6)).numpy()
    return dice, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    print(f"장치: {device} / steps {a.steps} / batch {a.bs}")
    data = load(SETS[:1] if a.quick else SETS)
    model = UNet().to(device)
    print(f"  U-Net 파라미터 {sum(p.numel() for p in model.parameters()):,}개")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.steps, pct_start=0.05)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    os.makedirs("models", exist_ok=True)
    t0, run = time.time(), 0.0
    for step in range(1, a.steps + 1):
        model.train()
        x, y = batch(data, a.bs, "tr", device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp):
            logit = model(x)
        logit = logit.float()
        loss = F.binary_cross_entropy_with_logits(logit, y) + dice_loss(logit, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
        if step % 500 == 0 or step == a.steps:
            dice, iou = validate(model, data, device, 5 if a.quick else 20)
            el = time.time() - t0
            print(f"  step {step:>5}/{a.steps} loss {run:.3f} | 검증 Dice 핵 {dice[0]:.3f} · 콜로니 {dice[1]:.3f} | IoU 핵 {iou[0]:.3f} · 콜로니 {iou[1]:.3f} "
                  f"({el/60:.1f}분, 남은 약 {el/step*(a.steps-step)/60:.0f}분)")
    dice, iou = validate(model, data, device, 5 if a.quick else 40)
    torch.save({"model": model.state_dict(), "dice": dice.tolist(), "iou": iou.tolist(), "steps": a.steps}, "models/p5_unet.pt")
    print(f"저장: models/p5_unet.pt | 최종 검증 Dice 핵 {dice[0]:.3f} · 콜로니 {dice[1]:.3f} | IoU 핵 {iou[0]:.3f} · 콜로니 {iou[1]:.3f}")


if __name__ == "__main__":
    main()
