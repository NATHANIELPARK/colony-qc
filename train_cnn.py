# train_cnn.py — PathMNIST 64px, 직접 만든 작은 CNN 학습
import sys, time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
import multiprocessing as mp
mp.set_start_method("fork", force=True)  # Python 3.14 기본값(forkserver) 대신 기존 방식 사용

try:
    from medmnist import PathMNIST
    from sklearn.metrics import f1_score
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

device = "cuda" if torch.cuda.is_available() else "cpu"
SIZE, BS, EPOCHS, LR = 64, 256, 10, 1e-3
torch.manual_seed(0)

# 전처리: 학습용은 뒤집기 증강, 평가용은 정규화만
norm = T.Normalize([0.5] * 3, [0.5] * 3)
tf_train = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ToTensor(), norm])
tf_eval = T.Compose([T.ToTensor(), norm])

def load(split, tf):
    return PathMNIST(split=split, transform=tf, size=SIZE, root="data", download=False)

try:
    train_ds, val_ds, test_ds = load("train", tf_train), load("val", tf_eval), load("test", tf_eval)
except Exception as e:
    sys.exit(f"데이터 로드 실패: {e} → explore_path.py를 먼저 실행했는지 확인")

def loader(ds, shuffle):
    return DataLoader(ds, batch_size=BS, shuffle=shuffle, num_workers=4, pin_memory=True)

train_dl, val_dl, test_dl = loader(train_ds, True), loader(val_ds, False), loader(test_ds, False)


class SmallCNN(nn.Module):
    def __init__(self, n_classes=9):
        super().__init__()
        self.features = nn.Sequential(
            # 블록 1 (예시): 3채널 → 32채널, 크기 64 → 32
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            # TODO 1-a: 블록 2 — 32 → 64채널, 크기 32 → 16 (블록 1과 같은 패턴)

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            # TODO 1-b: 블록 3 — 64 → 128채널, 크기 16 → 8
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 8x8 → 1x1
            nn.Flatten(),
            nn.Linear(128, n_classes)
            # TODO 1-c: 마지막 채널 수 → 클래스 수(9)로 가는 Linear 한 줄
        )

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    preds, ys = [], []
    for x, y in dl:
        out = model(x.to(device))
        preds.append(out.argmax(1).cpu())
        ys.append(y.squeeze(1))
    p, t = torch.cat(preds), torch.cat(ys)
    return (p == t).float().mean().item(), f1_score(t, p, average="macro")


model = SmallCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_f1 = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    t0, total_loss = time.time(), 0.0
    for x, y in train_dl:
        x, y = x.to(device), y.squeeze(1).long().to(device)

        # TODO 2: 학습 한 스텝 (5줄)
        optimizer.zero_grad()      # ① 이전 배치에서 쌓인 기울기 지우기
        out = model(x)             # ② 순전파: 이미지 → 클래스별 점수
        loss = criterion(out, y)   # ③ 예측 점수와 정답 비교 → 오차
        loss.backward()            # ④ 역전파: 오차에 대한 각 가중치의 기울기 계산
        optimizer.step()           # ⑤ 기울기 방향으로 가중치 한 걸음 이동
        total_loss += loss.item()
        
        #   ① 이전 기울기 초기화  ② 모델에 x 넣기  ③ loss 계산
        #   ④ 역전파            ⑤ 가중치 업데이트
        # 마지막에: total_loss += loss.item()

    val_acc, val_f1 = evaluate(model, val_dl)
    print(f"[{epoch:02d}] loss {total_loss/len(train_dl):.4f} | val acc {val_acc:.4f} f1 {val_f1:.4f} | {time.time()-t0:.0f}s")
    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save(model.state_dict(), "best_cnn.pt")

# val 기준으로 가장 좋았던 모델로 test 평가
model.load_state_dict(torch.load("best_cnn.pt"))
test_acc, test_f1 = evaluate(model, test_dl)
print(f"\nTEST acc {test_acc:.4f} | macro-F1 {test_f1:.4f}")
