# lab_models.py — 설정(config)으로 조립하는 CNN + 수용 영역(receptive field) 계산
import torch
import torch.nn as nn
import torch.nn.functional as F


def norm_layer(kind, ch):
    if kind == "bn":
        return nn.BatchNorm2d(ch)
    if kind == "gn":                       # GroupNorm: 배치 크기와 무관 → 작은 배치에서 안정적이라는 근거 (Wu & He, 2018)
        return nn.GroupNorm(min(8, ch), ch)
    if kind == "ln":                       # 채널 방향 LayerNorm (ConvNeXt 방식, Liu et al., 2022)
        return LayerNorm2d(ch)
    if kind == "none":
        return nn.Identity()
    raise ValueError(kind)


class LayerNorm2d(nn.Module):
    """(B,C,H,W)에서 위치마다 채널 방향으로 정규화 — 배치 통계를 쓰지 않음"""
    def __init__(self, ch):
        super().__init__()
        self.ln = nn.LayerNorm(ch)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def act_layer(kind):
    return {"relu": nn.ReLU(inplace=True), "gelu": nn.GELU(), "silu": nn.SiLU(inplace=True)}[kind]


class GeM(nn.Module):
    """Generalized Mean pooling: p=1이면 평균, p→∞면 최대 풀링 (Radenović et al., 2018). p는 학습됨"""
    def __init__(self, p=3.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))

    def forward(self, x):
        return F.adaptive_avg_pool2d(x.clamp(min=1e-6).pow(self.p), 1).pow(1.0 / self.p)


class ConfigCNN(nn.Module):
    """
    블록 = [Conv(k) → Norm → Act] × convs_per_block → 다운샘플(max/avg/stride)
    채널: width → width×2 → width×4 … (최대 max_width)
    헤드: 전역 풀링(gap/gmp/gem) → Dropout → Linear(2)
    """
    def __init__(self, in_ch=1, depth=3, width=32, max_width=256, kernel=3, first_kernel=None,
                 convs_per_block=1, norm="bn", act="relu", down="max", head_pool="gap", dropout=0.0, n_classes=2):
        super().__init__()
        layers, ch = [], in_ch
        self.rf_info = []
        rf, jump = 1, 1
        for b in range(depth):
            out = min(width * (2 ** b), max_width)
            for c in range(convs_per_block):
                k = first_kernel if (b == 0 and c == 0 and first_kernel) else kernel
                stride = 2 if (down == "stride" and c == convs_per_block - 1) else 1
                layers += [nn.Conv2d(ch, out, k, stride=stride, padding=k // 2, bias=(norm == "none")),
                           norm_layer(norm, out), act_layer(act)]
                rf += (k - 1) * jump
                jump *= stride
                ch = out
            if down in ("max", "avg"):
                layers.append(nn.MaxPool2d(2) if down == "max" else nn.AvgPool2d(2))
                rf += jump
                jump *= 2
            self.rf_info.append(rf)
        self.features = nn.Sequential(*layers)
        self.pool = {"gap": nn.AdaptiveAvgPool2d(1), "gmp": nn.AdaptiveMaxPool2d(1), "gem": GeM()}[head_pool]
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(ch, n_classes))
        self.receptive_field = rf

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


class ResBlock(nn.Module):
    """
    3x3 conv 2개짜리 블록. variant:
      plain  : Conv-Norm-Act-Conv-Norm-Act            (잔차 연결 없음, 대조군)
      post   : Conv-Norm-Act-Conv-Norm, +skip, Act    (원조 ResNet, He et al. 2016a)
      pre    : Norm-Act-Conv-Norm-Act-Conv, +skip     (pre-activation, He et al. 2016b)
               norm="ln"이면 Pre-LN (정규화를 블록 앞에, skip 경로에는 아무것도 없음)
    """
    def __init__(self, ch, variant, norm, act):
        super().__init__()
        self.variant = variant
        c = lambda: nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        if variant == "pre":
            self.body = nn.Sequential(norm_layer(norm, ch), act_layer(act), c(), norm_layer(norm, ch), act_layer(act), c())
        else:
            self.body = nn.Sequential(c(), norm_layer(norm, ch), act_layer(act), c(), norm_layer(norm, ch))
        self.act = act_layer(act)

    def forward(self, x):
        if self.variant == "plain":
            return self.act(self.body(x))
        if self.variant == "post":
            return self.act(x + self.body(x))
        return x + self.body(x)


class ConfigResNet(nn.Module):
    """stem(3x3) → [MaxPool → 1x1 채널 확장 → ResBlock × blocks_per_stage] × depth → (pre면 Norm-Act) → GAP → Linear"""
    def __init__(self, in_ch=1, depth=5, width=16, max_width=256, blocks_per_stage=1, variant="post",
                 norm="bn", act="relu", dropout=0.0, n_classes=2):
        super().__init__()
        layers = [nn.Conv2d(in_ch, width, 3, padding=1, bias=False)]
        if variant != "pre":
            layers += [norm_layer(norm, width), act_layer(act)]
        rf, jump, ch = 3, 1, width
        for s in range(depth):
            out = min(width * (2 ** s), max_width)
            layers.append(nn.MaxPool2d(2))
            rf += jump
            jump *= 2
            if out != ch:
                layers.append(nn.Conv2d(ch, out, 1, bias=False))
                ch = out
            for _ in range(blocks_per_stage):
                layers.append(ResBlock(ch, variant, norm, act))
                rf += 4 * jump
        if variant == "pre":
            layers += [norm_layer(norm, ch), act_layer(act)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(ch, n_classes))
        self.receptive_field = rf

    def forward(self, x):
        return self.head(self.features(x))


def build_model(cfg):
    m = cfg.get("model", {})
    kind = m.get("type", "cnn")
    if kind == "cnn":
        args = {k: v for k, v in m.items() if k != "type"}
        return ConfigCNN(**args)
    if kind == "resnet":
        return ConfigResNet(**{k: v for k, v in m.items() if k != "type"})
    raise ValueError(f"알 수 없는 모델 종류: {kind}")


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
