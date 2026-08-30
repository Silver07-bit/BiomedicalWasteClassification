import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# Configuration
DATA_DIR = "./dataset"  # Root path containing all category folders
MODEL_SAVE_PATH = "best_model.pth"
CLASSES_SAVE_PATH = "class_names.json"
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff')


class NestedFolderDataset(Dataset):
    """Custom dataset to handle structures like: Category / Subfolder / Image"""

    def __init__(self, root_dir, split_folder_name="Train images", transform=None, class_to_idx=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        # Find classes automatically if not provided
        if class_to_idx is None:
            self.classes = sorted([
                d for d in os.listdir(root_dir)
                if os.path.isdir(os.path.join(root_dir, d))
            ])
            self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        else:
            self.class_to_idx = class_to_idx
            self.classes = list(self.class_to_idx.keys())

        # Collect image file paths
        for class_name, idx in self.class_to_idx.items():
            split_path = os.path.join(root_dir, class_name, split_folder_name)
            if not os.path.exists(split_path):
                continue

            for file_name in os.listdir(split_path):
                if file_name.lower().endswith(IMAGE_EXTENSIONS):
                    full_path = os.path.join(split_path, file_name)
                    self.samples.append((full_path, idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, target


def train():
    print(f"Using device: {DEVICE}")

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load datasets using nested folder structure
    train_dataset = NestedFolderDataset(DATA_DIR, split_folder_name="Train images", transform=train_transform)
    val_dataset = NestedFolderDataset(DATA_DIR, split_folder_name="Test images", transform=val_transform,
                                      class_to_idx=train_dataset.class_to_idx)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Save class mapping
    class_names = train_dataset.classes
    with open(CLASSES_SAVE_PATH, "w") as f:
        json.dump(class_names, f)
    print(f"Detected {len(class_names)} classes: {class_names}")
    print(f"Training samples: {len(train_dataset)} | Testing/Validation samples: {len(val_dataset)}")

    # Model Setup
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training & Validation
    best_acc = 0.0
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / len(train_dataset) if len(train_dataset) > 0 else 0
        epoch_acc = correct / total if total > 0 else 0

        # Evaluation on Test images
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = val_correct / val_total if val_total > 0 else 0
        print(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} - Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | Test Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"--> Best model saved with accuracy: {best_acc:.4f}")

    print("Training finished!")


if __name__ == "__main__":
    train()