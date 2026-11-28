import sys
try:
    import torch
except ImportError:
    sys.exit("torch 미설치: pip install torch torchvision")

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM: {vram:.1f} GB")
else:
    print("GPU 없음 -> CPU 모드로 진행")
    print("CPU 스레드 수:", torch.get_num_threads())

try:
    import medmnist
    print("medmnist:", medmnist.__version__)
except ImportError:
    print("medmnist 미설치: pip install medmnist")
