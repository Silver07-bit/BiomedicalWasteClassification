import os
import shutil
from ultralytics import YOLO

# Configuration
SOURCE_DIR = "./dataset"          # Path to your current nested dataset
YOLO_DIR = "./yolo_dataset"       # Temporary directory formatted for YOLOv8
MODEL_SAVE_PATH = "best_model.pt" # YOLO models save as .pt files
EPOCHS = 10
BATCH_SIZE = 32
IMAGE_SIZE = 224

def prepare_yolo_dataset(src_root, dst_root):
    """
    Reorganizes your custom folder structure:
        dataset/Category/(Train images | Test images)/img.jpg
    Into YOLO's standard classification format:
        yolo_dataset/train/Category/img.jpg
        yolo_dataset/val/Category/img.jpg
    """
    print("Preparing dataset structure for YOLOv8...")
    
    if os.path.exists(dst_root):
        shutil.rmtree(dst_root)

    train_dst = os.path.join(dst_root, "train")
    val_dst = os.path.join(dst_root, "val")

    categories = [d for d in os.listdir(src_root) if os.path.isdir(os.path.join(src_root, d))]

    for category in categories:
        cat_path = os.path.join(src_root, category)
        
        # Train images mapping
        src_train = os.path.join(cat_path, "Train images")
        dst_train_cat = os.path.join(train_dst, category)
        if os.path.exists(src_train):
            os.makedirs(dst_train_cat, exist_ok=True)
            for img in os.listdir(src_train):
                shutil.copy2(os.path.join(src_train, img), os.path.join(dst_train_cat, img))

        # Test/Validation images mapping
        src_test = os.path.join(cat_path, "Test images")
        dst_val_cat = os.path.join(val_dst, category)
        if os.path.exists(src_test):
            os.makedirs(dst_val_cat, exist_ok=True)
            for img in os.listdir(src_test):
                shutil.copy2(os.path.join(src_test, img), os.path.join(dst_val_cat, img))

    print(f"Dataset successfully formatted at: {os.path.abspath(dst_root)}")


def train_yolo():
    # Format folder structure
    prepare_yolo_dataset(SOURCE_DIR, YOLO_DIR)

    # Load pre-trained YOLOv8 Nano Classification Model
    model = YOLO("yolov8n-cls.pt")

    # Train model
    print("Starting YOLOv8 Training...")
    results = model.train(
        data=os.path.abspath(YOLO_DIR),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        project="yolo_runs",
        name="pbw_classifier",
        exist_ok=True
    )

    # Export best model weights to current directory
    best_weights = os.path.join("yolo_runs", "pbw_classifier", "weights", "best.pt")
    if os.path.exists(best_weights):
        shutil.copy2(best_weights, MODEL_SAVE_PATH)
        print(f"--> Best model saved as: {MODEL_SAVE_PATH}")

    print("Training finished!")


if __name__ == "__main__":
    train_yolo()
