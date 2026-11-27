from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CASIADataset
from models.cnn_baseline import CNNBaseline


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# DATASET
# ==========================================

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

train_dataset = CASIADataset(
    DATA_DIR,
    split="train"
)

val_dataset = CASIADataset(
    DATA_DIR,
    split="val"
)

print(f"Train samples      : {len(train_dataset)}")
print(f"Validation samples : {len(val_dataset)}")


# ==========================================
# DATALOADER
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# DEVICE
# ==========================================

print("\nDevice:", DEVICE)


# ==========================================
# MODEL
# ==========================================

model = CNNBaseline().to(DEVICE)


# ==========================================
# LOSS & OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# TRAINING
# ==========================================

best_val_accuracy = 0.0

train_losses = []
train_accuracies = []

val_losses = []
val_accuracies = []


print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)


for epoch in range(EPOCHS):

    # --------------------------------------
    # TRAIN
    # --------------------------------------

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels, masks in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total


    # --------------------------------------
    # VALIDATION
    # --------------------------------------

    model.eval()

    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels, masks in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss = val_running_loss / len(val_loader)
    val_accuracy = 100 * val_correct / val_total


    # --------------------------------------
    # SAVE HISTORY
    # --------------------------------------

    train_losses.append(train_loss)
    train_accuracies.append(train_accuracy)

    val_losses.append(val_loss)
    val_accuracies.append(val_accuracy)


    # --------------------------------------
    # PRINT RESULTS
    # --------------------------------------

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.2f}%"
    )


    # --------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        model_path = MODEL_DIR / "cnn_baseline_best.pth"

        torch.save(
            model.state_dict(),
            model_path
        )

        print(
            f"  ✓ Best model saved: "
            f"{model_path}"
        )


# ==========================================
# TRAINING COMPLETE
# ==========================================

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")

print(
    f"Model saved at:\n"
    f"{MODEL_DIR / 'cnn_baseline_best.pth'}"
)