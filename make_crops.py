# make_crops.py
# Cắt ảnh từ bounding box YOLO (YOLOv11) sang dataset phân loại theo class.
# Tạo ra: cls_crops/train/<class>/*.jpg, cls_crops/val/<class>/*.jpg, cls_crops/test/<class>/*.jpg

from pathlib import Path
from PIL import Image
import yaml

# Thư mục gốc project (nơi đặt file này)
ROOT = Path(__file__).resolve().parent

# Thư mục dataset YOLO
DATASET_ROOT = ROOT / "dataset"

# Đường dẫn tới data.yaml
DATA_YAML = DATASET_ROOT / "data.yaml"


def load_id2name():
    """Đọc 'names' từ data.yaml và trả về dict: id -> tên lớp"""
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Không tìm thấy data.yaml tại: {DATA_YAML}")

    with open(DATA_YAML, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = cfg.get("names", {})

    if isinstance(names, dict):
        # {"0": "Bees", "1": "Butterfly", ...}
        return {int(k): v for k, v in names.items()}
    else:
        # ["Bees", "Butterfly", ...]
        return {i: n for i, n in enumerate(names)}


def process_split(split_folder: str, out_split_name: str, id2name: dict):
    """
    split_folder: 'train', 'valid', 'test' trong thư mục dataset
    out_split_name: 'train', 'val', 'test' cho dataset phân loại
    """
    img_dir = DATASET_ROOT / split_folder / "images"
    labels_dir = DATASET_ROOT / split_folder / "labels"

    print(f"🔍 Split: {split_folder}")
    print(f"   Images: {img_dir}")
    print(f"   Labels: {labels_dir}")

    if not img_dir.exists():
        print("   ❌ Không tìm thấy thư mục images, bỏ qua split này.")
        return
    if not labels_dir.exists():
        print("   ❌ Không tìm thấy thư mục labels, bỏ qua split này.")
        return

    # Thư mục output: cls_crops/train, cls_crops/val, cls_crops/test
    out_root = ROOT / "cls_crops" / out_split_name
    out_root.mkdir(parents=True, exist_ok=True)

    num_crops = 0

    # Duyệt tất cả file nhãn .txt
    for label_path in sorted(labels_dir.glob("*.txt")):
        stem = label_path.stem

        # Tìm file ảnh tương ứng (thử nhiều đuôi)
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            candidate = img_dir / f"{stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            print(f"   ⚠️ Không tìm thấy ảnh cho label {label_path.name}")
            continue

        # Mở ảnh
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"   ⚠️ Lỗi mở ảnh {img_path}: {e}")
            continue

        w_img, h_img = img.size

        # Đọc các bounding box trong file nhãn
        with open(label_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]

        for idx, line in enumerate(lines):
            parts = line.split()
            if len(parts) != 5:
                print(f"   ⚠️ Dòng nhãn không hợp lệ trong {label_path.name}: {line}")
                continue

            cls_id = int(float(parts[0]))
            xc = float(parts[1]) * w_img
            yc = float(parts[2]) * h_img
            bw = float(parts[3]) * w_img
            bh = float(parts[4]) * h_img

            # Chuyển YOLO (x_center, y_center, w, h) -> (x1, y1, x2, y2)
            x1 = max(int(xc - bw / 2), 0)
            y1 = max(int(yc - bh / 2), 0)
            x2 = min(int(xc + bw / 2), w_img)
            y2 = min(int(yc + bh / 2), h_img)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = img.crop((x1, y1, x2, y2))

            cls_name = id2name.get(cls_id, str(cls_id))
            out_dir = out_root / cls_name
            out_dir.mkdir(parents=True, exist_ok=True)

            out_name = f"{stem}_{idx}.jpg"
            out_path = out_dir / out_name

            try:
                crop.save(out_path, format="JPEG", quality=95)
                num_crops += 1
            except Exception as e:
                print(f"   ⚠️ Lỗi lưu crop {out_path}: {e}")

    print(f"   ✅ Đã tạo {num_crops} crop cho split '{split_folder}' -> {out_root}")


def main():
    id2name = load_id2name()
    print(f"📄 Using data.yaml: {DATA_YAML}")

    # dataset/train  -> cls_crops/train
    process_split("train", "train", id2name)

    # dataset/valid -> cls_crops/val
    process_split("valid", "val", id2name)

    # dataset/test  -> cls_crops/test
    process_split("test", "test", id2name)

    print(f"🎯 Done! Cropped dataset saved to: {ROOT / 'cls_crops'}")


if __name__ == "__main__":
    main()
