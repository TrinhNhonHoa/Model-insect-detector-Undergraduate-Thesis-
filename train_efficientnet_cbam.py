import os
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# ====================== CẤU HÌNH CHUNG ======================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = Path("cls_crops")         # thư mục chứa train/ và val/
BATCH_SIZE = 24
NUM_EPOCHS = 20
IMG_SIZE = 224
LR = 1e-4

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
LOG_CSV = LOG_DIR / "effnet_cbam_log.csv"

# ====================== CBAM MODULE ======================

class ChannelAttention(nn.Module):
    def __init__(self, in_ch, r=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_ch, in_ch // r, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_ch // r, in_ch, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg = self.avg_pool(x).view(b, c)
        maxv = self.max_pool(x).view(b, c)
        out = self.mlp(avg) + self.mlp(maxv)
        out = self.sigmoid(out).view(b, c, 1, 1)
        return x * out


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        maxv, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg, maxv], dim=1)
        attn = self.sigmoid(self.conv(x_cat))
        return x * attn


class CBAM(nn.Module):
    def __init__(self, channels, r=16, spatial_kernel=7):
        super().__init__()
        self.ca = ChannelAttention(channels, r)
        self.sa = SpatialAttention(spatial_kernel)

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x

# ====================== MODEL WRAPPER ======================

class EffNetB3_CBAM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        base = models.efficientnet_b3(
            weights=models.EfficientNet_B3_Weights.DEFAULT
        )

        self.features = base.features      # backbone
        last_ch = base.classifier[1].in_features

        # CBAM chèn sau toàn bộ backbone
        self.cbam = CBAM(channels=base.features[-1][0].out_channels)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(last_ch, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# ====================== HÀM TẠO DATALOADER ======================

def create_dataloaders():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(DATA_ROOT / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_ROOT / "val", transform=val_tf)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader   = DataLoader(
        val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True
    )

    return train_ds, val_ds, train_loader, val_loader

# ====================== GHI HEADER LOG CSV ======================

def init_csv_log():
    if not LOG_CSV.exists():
        with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "lr",
                "epoch_time_sec"
            ])

# ====================== TRAIN LOOP ======================

def train():
    print(f"➡ Device: {DEVICE}")
    train_ds, val_ds, train_loader, val_loader = create_dataloaders()

    num_classes = len(train_ds.classes)
    print("➡ Classes:", train_ds.classes)
    print(f"➡ Train images: {len(train_ds)}, Val images: {len(val_ds)}")
    print(f"➡ Num classes: {num_classes}")
    print("-" * 60)

    model = EffNetB3_CBAM(num_classes=num_classes).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    BEST_PATH = "cls_best_efficientnet_cbam.pth"
    best_val_acc = 0.0

    init_csv_log()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()

        # -------- TRAIN --------
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (imgs, labels) in enumerate(train_loader, start=1):
            imgs = imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # log mini-batch thưa thưa cho đỡ spam
            if batch_idx % 20 == 0 or batch_idx == len(train_loader):
                print(
                    f"  [Train] Epoch {epoch}/{NUM_EPOCHS} "
                    f"Batch {batch_idx}/{len(train_loader)} "
                    f"Loss: {loss.item():.4f}",
                    end="\r"
                )

        train_loss /= total if total > 0 else 1
        train_acc = correct / total if total > 0 else 0.0

        # -------- VALIDATION --------
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_loss /= total if total > 0 else 1
        val_acc = correct / total if total > 0 else 0.0

        scheduler.step(val_loss)
        lr_current = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start
        eta_sec = epoch_time * (NUM_EPOCHS - epoch)

        print("\n" + "-" * 60)
        print(
            f"Epoch {epoch:03d}/{NUM_EPOCHS} | "
            f"Time: {epoch_time/60:.2f} min | LR: {lr_current:.6f}"
        )
        print(
            f"  Train: loss={train_loss:.4f}, acc={train_acc:.4f}  "
            f"|  Val: loss={val_loss:.4f}, acc={val_acc:.4f}"
        )
        print(f"  ETA còn lại ≈ {eta_sec/60:.2f} phút")
        print("-" * 60)

        # -------- GHI LOG CSV --------
        with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{train_loss:.6f}",
                f"{train_acc:.6f}",
                f"{val_loss:.6f}",
                f"{val_acc:.6f}",
                f"{lr_current:.8f}",
                f"{epoch_time:.3f}",
            ])

        # -------- LƯU BEST MODEL --------
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": train_ds.classes,
                },
                BEST_PATH,
            )
            print(f"  🔥 New best model saved: {BEST_PATH} (val_acc={val_acc:.4f})")

    print("✅ Training finished. Best val_acc =", best_val_acc)


if __name__ == "__main__":
    train()
