# combined_infer.py
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
from pathlib import Path
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==== CONFIG ====
YOLO_WEIGHTS = "best.pt"                       # đường dẫn model YOLOv11n đã train
CLS_WEIGHTS  = "cls_best_efficientnet_cbam.pth"  # model EfficientNet-B3 + CBAM
IMG_SIZE_CLS = 300    # hoặc 224, nhưng phải trùng lúc bạn train

# ---------- CBAM MODULE ----------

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


# ---------- CLASSIFIER MODEL ----------

class EffNetB3_CBAM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        base = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
        self.features = base.features
        last_ch = base.classifier[1].in_features

        # CBAM sau backbone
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


# ---------- LOAD MODELS ----------

print("🔹 Loading YOLO model...")
yolo_model = YOLO(YOLO_WEIGHTS)

print("🔹 Loading classifier model (EfficientNet-B3 + CBAM)...")
checkpoint = torch.load(CLS_WEIGHTS, map_location=DEVICE)
class_names = checkpoint["classes"]  # list tên lớp
num_classes = len(class_names)

cls_model = EffNetB3_CBAM(num_classes=num_classes).to(DEVICE)
cls_model.load_state_dict(checkpoint["model_state"])
cls_model.eval()

print("Classes:", class_names)

# ---------- TRANSFORMS ----------

cls_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE_CLS, IMG_SIZE_CLS)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ---------- HELPER: DETECT + CLASSIFY ----------

def detect_and_classify(image_path, conf=0.25):
    """
    Chạy YOLOv11n để phát hiện côn trùng, sau đó crop từng bounding box
    và phân loại bằng EfficientNet-B3 + CBAM.
    """
    img_path = str(image_path)
    print(f"\n📷 Image: {img_path}")

    # 1. Chạy YOLO
    results = yolo_model(img_path, conf=conf, verbose=False)[0]
    boxes = results.boxes

    if boxes is None or boxes.shape[0] == 0:
        print("❌ Không phát hiện đối tượng nào.")
        return

    # Load ảnh bằng PIL để crop
    pil_img = Image.open(img_path).convert("RGB")

    crops = []
    crop_boxes = []

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        # Crop bằng PIL
        crop = pil_img.crop((x1, y1, x2, y2))
        crop_boxes.append((i, x1, y1, x2, y2))
        crops.append(cls_tf(crop))

    # 2. Phân loại bằng EfficientNet-B3 + CBAM
    batch = torch.stack(crops).to(DEVICE)

    with torch.no_grad():
        logits = cls_model(batch)
        probs = torch.softmax(logits, dim=1)
        confs, preds = torch.max(probs, dim=1)

    # 3. In kết quả
    print(f"🔎 Found {len(crop_boxes)} objects:")
    for (i, x1, y1, x2, y2), cls_id, conf_cls in zip(crop_boxes, preds.cpu().tolist(), confs.cpu().tolist()):
        cls_name = class_names[cls_id]
        print(
            f"  Box #{i}: ({x1},{y1})-({x2},{y2}) "
            f"=> Classifier: {cls_name} (p={conf_cls:.3f})"
        )

    # Sau này nếu bạn muốn ghi đè nhãn YOLO:
    #   boxes.cls[i] = cls_id
    # và dùng results.plot() để vẽ lại.


if __name__ == "__main__":
    # Ví dụ test nhanh
    test_img = "test_image.jpg"   # đổi thành ảnh bạn muốn test
    detect_and_classify(test_img, conf=0.25)
