# webapi/main.py
from pathlib import Path
from io import BytesIO
import sys

import cv2
import numpy as np
from PIL import Image

import torch
from torch import nn
from torchvision import transforms

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from ultralytics import YOLO

# ---------------------------------------------------------------------
# 1. Đường dẫn & import model phân loại
# ---------------------------------------------------------------------
# ROOT = thư mục gốc project (nằm trên webapi/)
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))  # cho phép import file ở thư mục gốc

from train_efficientnet_cbam import EffNetB3_CBAM  # type: ignore

YOLO_WEIGHTS = ROOT / "best.pt"                      # YOLOv11n đã train
CLS_WEIGHTS = ROOT / "cls_best_efficientnet_cbam.pth"  # EfficientNet-B3 + CBAM
STATIC_DIR = Path(__file__).resolve().parent / "static"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------
# 2. Khởi tạo FastAPI & static
# ---------------------------------------------------------------------
app = FastAPI(title="Insect Detector – YOLOv11n + EfficientNet-B3 CBAM")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def home():
    index_path = STATIC_DIR / "index.html"
    return index_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------
# 3. Nạp YOLOv11n (detect) + EfficientNet-B3 CBAM (classify)
# ---------------------------------------------------------------------
# YOLO
yolo_model = YOLO(str(YOLO_WEIGHTS))
YOLO_NAMES = yolo_model.model.names  # nếu cần dùng tên lớp gốc YOLO

# EfficientNet-B3 + CBAM
ckpt = torch.load(CLS_WEIGHTS, map_location=DEVICE)
cls_names = ckpt["classes"]  # list tên lớp: Bees, Butterfly, ...

cls_model = EffNetB3_CBAM(num_classes=len(cls_names)).to(DEVICE)
cls_model.load_state_dict(ckpt["model_state"])
cls_model.eval()

# Transform cho ảnh crop (giống val_tf trong train_efficientnet_cbam)
IMG_SIZE = 224  # đúng với file train (nếu bạn dùng 300 thì đổi thành 300)
cls_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


# ---------------------------------------------------------------------
# 4. Hàm tiện ích: YOLO detect → crop → EfficientNet classify → vẽ box
# ---------------------------------------------------------------------
def run_yolo_and_refine(image_pil: Image.Image, conf: float, iou: float, imgsz: int):
    """
    Trả lại:
        annotated_pil : ảnh đã vẽ bbox + nhãn mới (EfficientNet)
        dets_json     : list dict phục vụ /predict/json
    """
    # Chạy YOLO trên ảnh gốc
    results = yolo_model.predict(
        image_pil,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=DEVICE,
        verbose=False,
    )
    r = results[0]

    # Nếu không phát hiện gì: coi toàn bộ ảnh là một bbox
    if r.boxes is None or len(r.boxes) == 0:
        w, h = image_pil.size
        boxes_xyxy = np.array([[0, 0, w, h]], dtype=int)
        det_confs = [1.0]
    else:
        boxes_xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
        det_confs = r.boxes.conf.cpu().numpy().tolist()

    # Crop vùng ảnh theo bbox -> Đây là ảnh input cho EfficientNet-B3 + CBAM
    crops = []
    for (x1, y1, x2, y2) in boxes_xyxy:
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image_pil.width, x2)
        y2 = min(image_pil.height, y2)
        crops.append(image_pil.crop((x1, y1, x2, y2)))

    # Chuẩn bị dữ liệu & phân loại với EfficientNet-CBAM
    batch_tensors = [cls_transform(c) for c in crops]
    batch = torch.stack(batch_tensors).to(DEVICE)

    # Resize + Normalize đúng chuẩn training
    with torch.no_grad():
        logits = cls_model(batch)
        probs = torch.softmax(logits, dim=1)
        cls_confs, idxs = torch.max(probs, dim=1)

    # EfficientNet output
    cls_confs = cls_confs.cpu().numpy().tolist()
    # cls_confs: độ tự tin phân loại (confidence)
    idxs = idxs.cpu().numpy().tolist()
    # idxs: index lớp → tên loài
    labels = [cls_names[i] for i in idxs]
    

    # Vẽ bbox + label lên ảnh gốc 
    img_np = np.array(image_pil)[:, :, ::-1].copy() 
    for (x1, y1, x2, y2), lab, d_conf, c_conf in zip(
        boxes_xyxy, labels, det_confs, cls_confs 
    ):
        text = f"{lab} ({c_conf:.2f})"
        cv2.rectangle(img_np, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.rectangle(img_np, (x1, y1 - 20), (x1 + 260, y1), (0, 255, 0), -1)
        cv2.putText(
            img_np,
            text,
            (x1 + 4, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    annotated_pil = Image.fromarray(img_np[:, :, ::-1])  # BGR -> RGB

    # JSON trả về cho /predict/json
    dets_json = []
    for (x1, y1, x2, y2), lab, d_conf, c_conf in zip(
        boxes_xyxy, labels, det_confs, cls_confs
    ):
        dets_json.append(
            {
                "xyxy": [int(x1), int(y1), int(x2), int(y2)],
                "class_name": lab,
                "det_conf": float(d_conf),   # confidence từ YOLO
                "cls_conf": float(c_conf),   # confidence từ EfficientNet
            }
        )

    return annotated_pil, dets_json


# ---------------------------------------------------------------------
# 5. API 1 – upload ảnh → trả ảnh PNG đã vẽ bbox + label mới
# ---------------------------------------------------------------------
@app.post("/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.50),
    imgsz: int = Form(640),
):
    image = Image.open(BytesIO(await file.read())).convert("RGB")

    annotated_pil, _ = run_yolo_and_refine(image, conf=conf, iou=iou, imgsz=imgsz)

    buf = BytesIO()
    annotated_pil.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


# ---------------------------------------------------------------------
# 6. API 2 – upload frame → trả JSON (phục vụ realtime camera)
# ---------------------------------------------------------------------
@app.post("/predict/json")
async def predict_json(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.50),
    imgsz: int = Form(640),
):
    image = Image.open(BytesIO(await file.read())).convert("RGB")
    _, dets = run_yolo_and_refine(image, conf=conf, iou=iou, imgsz=imgsz)

    return JSONResponse(
        {
            "detections": dets,
            "width": image.width,
            "height": image.height,
        }
    )
