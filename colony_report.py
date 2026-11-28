# colony_report.py — 저배율(4X/10X) 사진 한 장 → 콜로니별 크기 판정 + 사진 요약
# 순서: U-Net으로 콜로니 찾기 → 지름 측정 → ① 일차별 성장 기준선 대비 점수(z)로 조기 경보 ② 완료 시점 절대 크기 규칙으로 판정
# 근거(연구자 판독 174개 콜로니): 판독은 '완료 시점의 절대 크기'와 가장 잘 맞았고(HF 클론 AUC 0.96), 기준선 z는 그보다 낮았다(0.88) → z는 경보용
# 한계: 기준선은 HLA#1 한 세포주(1×10⁴ cells/cm² 파종)의 good 콜로니 27개로 만든 것. 외곽 spiky·내부 interaction은 이 배율에서 판정하지 못한다
# 실행(폴더 일괄): python colony_report.py --images "<사진 폴더>" --day 5 --method clump [--mag 4]
import os
import re
import sys
import glob
import json
import argparse

import numpy as np

try:
    import torch
    import colony_lowmag as C
    import colony_unet as U
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e}")

EARLY_D = 3                                   # seeding 후 72시간(D3)까지는 ROCKi 영향이 남은 초기 상태 → 판정 보류
SIZE_D = 5                                    # 이 일차부터 절대 크기 규칙 적용
SIZE_MIN = {"clump": 500.0, "single": 300.0}  # 완료 시점 최소 콜로니 지름 (µm)
MIN_CORE = 0.35                               # 가는 부분을 깎았을 때 남는 면적 비율이 이보다 작으면 부유물 사슬로 봄
MIN_SOLIDITY = 0.70                           # 이보다 움푹 들어간 모양은 콜로니 하나가 아님(바닥 긁힌 줄 + 콜로니, 여러 콜로니 병합). 판독 콜로니는 전부 0.85 이상
PIECE_UM = 80.0                               # D4 이후 이보다 작은 것은 죽은 세포·세포 조각일 수 있어 콜로니로 세지 않음
Z_WARN = -1.0                                 # 기준선보다 1σ 넘게 작으면 성장 지연 경보
_S = {}


def baseline():
    if "b" not in _S:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "growth_baseline.json")
        if not os.path.exists(p):
            sys.exit("growth_baseline.json 없음")
        _S["b"] = json.load(open(p))
    return _S["b"]


def expected(day):
    """일차 → (기대 지름, 경보선 지름) µm"""
    b = baseline()
    return float(np.exp(b["a"] + b["b"] * day)), float(np.exp(b["a"] + b["b"] * day + Z_WARN * b["s"]))


def unet():
    if "m" not in _S:
        _S["dev"] = "cuda" if torch.cuda.is_available() else "cpu"
        _S["m"] = U.load_model(_S["dev"])
    return _S["m"], _S["dev"]


def judge(c, day, method):
    """콜로니 하나 → (판정, 이유). 가장자리에 걸린 콜로니의 지름은 '최소 이만큼'이라는 하한값"""
    d, cut = c["diam_um"], c["touch"]
    if c["solidity"] < MIN_SOLIDITY:
        return "검출 의심", f"모양이 콜로니 하나로 보기 어려움(solidity {c['solidity']:.2f}) — 여러 콜로니가 붙었거나 긁힌 줄이 함께 잡혔을 수 있어 크기 판정 제외"
    if c.get("core", 1) < MIN_CORE and not cut:
        return "검출 의심", "가늘고 긴 모양 — 부유물이 이어진 것일 수 있어 콜로니로 세지 않음"
    piece = min(PIECE_UM, expected(day)[0] * float(np.exp(-3 * baseline()["s"]))) if day is not None else 0
    if d < piece and not cut:
        return "작은 조각", f"{d:.0f}µm — 죽은 세포·세포 조각일 수 있어 콜로니로 세지 않음"
    if day is None:
        return "측정만", "일차를 넣으면 크기 판정을 합니다"
    if day <= EARLY_D:
        return "보류", f"D{day:g}: 초기 상태(72시간 이내) — 콜로니별 판정 안 함, 개수·밀도만 확인"
    b = baseline()
    z = (np.log(d) - (b["a"] + b["b"] * day)) / b["s"]
    c["z"] = float(z)
    lim = SIZE_MIN[method or "single"]
    if day >= SIZE_D:
        if d >= lim:
            return "크기 통과", f"{d:.0f}µm ≥ {lim:.0f}µm — 크기만 통과, 세포 상태는 고배율 확인 필요"
        if cut:
            return "측정 불가", f"화면에 일부만 찍힘(보이는 부분 {d:.0f}µm) — 전체가 보이게 다시 촬영"
        return "크기 미달", f"{d:.0f}µm < {lim:.0f}µm (D{day:g}) — 증식 부족"
    if cut:
        return ("정상 범위", f"일부만 찍혔지만 보이는 부분만으로 기준선 이상 (z {z:+.1f})") if z >= Z_WARN else ("측정 불가", "화면에 일부만 찍힘")
    if z < Z_WARN:
        return "성장 지연", f"기준선보다 작음 (z {z:+.1f}, D{day:g} 기대 {expected(day)[0]:.0f}µm)"
    return "정상 범위", f"기준선 범위 안 (z {z:+.1f})"


def report(path, mag=None, day=None, method=None):
    """사진 한 장 분석. mag: TIFF는 None(메타데이터 사용), JPG 등은 4 또는 10"""
    m, dev = unet()
    is_tif = path.lower().endswith((".tif", ".tiff"))
    if not is_tif and mag not in C.FIELD_UM:
        raise ValueError("JPG/PNG는 대물렌즈 배율(4 또는 10)을 지정해야 합니다")
    o = U.find_colonies(path, m, dev, None if is_tif else mag)
    if o["um_px"] is None:
        raise ValueError("TIFF에 배율 정보가 없습니다 → 배율을 직접 지정해 주세요")
    H, W = o["mask"].shape
    area_cm2 = H * W * C.UM ** 2 / 1e8
    cols = sorted(o["colonies"], key=lambda c: -c["diam_um"])
    for i, c in enumerate(cols, 1):
        c["no"] = i
        c["verdict"], c["reason"] = judge(c, day, method)
    real = [c for c in cols if c["verdict"] not in ("작은 조각", "검출 의심")]
    whole = [c for c in real if not c["touch"]]
    cnt = {}
    for c in cols:
        cnt[c["verdict"]] = cnt.get(c["verdict"], 0) + 1
    notes = []
    if method is None and day is not None and day >= SIZE_D:
        notes.append(f"배양 방식을 모름 → 느슨한 기준({SIZE_MIN['single']:.0f}µm) 적용")
    if o["confluency"] > 0.8:
        notes.append("콜로니가 화면의 80% 이상 — 콜로니끼리 붙어 개별 크기를 잴 수 없는 상태일 수 있음")
    if day is not None and day <= EARLY_D and real:
        notes.append(f"D{day:g}은 초기 상태라 콜로니별 good/bad는 보류 — 이 시점에는 부착 밀도({len(real) / area_cm2:.0f}개/cm²)와 크기 분포만 확인")
    if not real:
        notes.append("콜로니를 찾지 못함 — 배율·초점 확인")
    if o.get("n_dropped"):
        notes.append(f"질감이 약한 영역 {o['n_dropped']}개는 바닥 무늬·부유물로 보고 제외")
    if len(real) >= 3 and day is not None and day >= SIZE_D and cnt.get("크기 미달", 0) >= 0.5 * len(real):
        notes.append("콜로니 절반 이상이 크기 미달 — 증식 부진(파종 밀도·세포 상태 확인)")
    o.update({"colonies": cols, "n": len(real), "n_whole": len(whole), "area_cm2": area_cm2, "per_cm2": len(real) / area_cm2,
              "confluency": float(sum(c["area_um2"] for c in real) / (H * W * C.UM ** 2)),
              "median_um": float(np.median([c["diam_um"] for c in whole])) if whole else None, "counts": cnt, "notes": notes,
              "day": day, "method": method})
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--day", type=float, default=None)
    ap.add_argument("--method", choices=["clump", "single"], default=None)
    ap.add_argument("--mag", type=int, choices=[4, 10], default=None)
    ap.add_argument("--out", default="colony_report.csv")
    a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(a.images, "**", "*"), recursive=True) if f.lower().endswith((".tif", ".tiff", ".jpg", ".jpeg", ".png")))
    if not files:
        sys.exit(f"{a.images} 에 사진이 없음")
    rows = ["file,no,diam_um,cut,z,verdict,reason"]
    for f in files:
        n = os.path.basename(f)
        mag = a.mag or (4 if re.search(r"4x|40x", n, re.I) else 10)
        try:
            o = report(f, mag, a.day, a.method)
        except Exception as e:
            print(f"건너뜀 {n}: {e}")
            continue
        med = f"{o['median_um']:.0f}µm" if o["median_um"] else "-"
        print(f"{n[:50]:<50} 콜로니 {o['n']:>2} | 면적 {o['confluency']*100:4.1f}% | 중앙 지름 {med:>7} | {o['counts']}")
        for c in o["colonies"]:
            rows.append(f"\"{n}\",{c['no']},{c['diam_um']:.0f},{int(c['touch'])},{c.get('z', float('nan')):.2f},{c['verdict']},\"{c['reason']}\"")
    open(a.out, "w", encoding="utf-8-sig").write("\n".join(rows))
    print(f"저장: {a.out}")


if __name__ == "__main__":
    main()
