# ============================================================
# src/train.py
# Fine-tunes YOLOv8n on the roundnet dataset
# Usage: python src/train.py
# ============================================================

from ultralytics import YOLO
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent
DATA_YAML = BASE_DIR / "data/dataset/roundnet-vision-5/data.yaml"
WEIGHTS   = BASE_DIR / "models/weights"

# ── Training config ───────────────────────────────────────
MODEL      = "yolov8n.pt"   # nano — fastest, good for small datasets
EPOCHS     = 50             # enough for 217 images
IMG_SIZE   = 640            # matches Roboflow export size
BATCH      = 8              # safe for CPU training
WORKERS    = 2


def train():
    print("Loading YOLOv8n base model...")
    model = YOLO(MODEL)  # downloads pretrained weights automatically

    print(f"Training on {DATA_YAML}")
    results = model.train(
        data    = str(DATA_YAML),
        epochs  = EPOCHS,
        imgsz   = IMG_SIZE,
        batch   = BATCH,
        workers = WORKERS,
        project = str(WEIGHTS),
        name    = "roundnet_v2",
        device  = "cpu",        # change to 0 if you have a GPU
        verbose = True
    )

    print("\nTraining complete.")
    print(f"Best weights saved to: {WEIGHTS}/roundnet_v2/weights/best.pt")
    return results


if __name__ == "__main__":
    train()