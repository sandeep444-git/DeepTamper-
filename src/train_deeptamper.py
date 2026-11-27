import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CASIADataset
from models.deeptamper_spatial import DeepTamperSpatial


# ==========================================================
# SETTINGS
# ==========================================================

BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 0.001

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# Correct dataset paths
TRAIN_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "train"
)

VAL_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "val"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "models"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "deeptamper_spatial_best.pth"
)


# ==========================================================
# DEVICE
# ==========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("DEEPTAMPER SPATIAL MODEL TRAINING")
print("=" * 60)

print("Device:", device)

if device.type == "cpu":
    print("CPU training enabled.")
else:
    print("GPU training enabled.")


# ==========================================================
# DATASET
# ==========================================================

print("\nLoading training dataset...")

train_dataset = CASIADataset(
    TRAIN_DIR
)

print("\nLoading validation dataset...")

val_dataset = CASIADataset(
    VAL_DIR
)

print()
print("Train samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# ==========================================================
# CHECK DATASET
# ==========================================================

if len(train_dataset) == 0:

    raise RuntimeError(
        "Training dataset is empty!"
    )

if len(val_dataset) == 0:

    raise RuntimeError(
        "Validation dataset is empty!"
    )


# ==========================================================
# DATALOADER
# ==========================================================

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


# ==========================================================
# MODEL
# ==========================================================

print("\nCreating model...")

model = DeepTamperSpatial().to(device)

print("Model created successfully.")


# ==========================================================
# LOSS FUNCTIONS
# ==========================================================

# Classification:
# Real = 0
# Tampered = 1

classification_loss = nn.CrossEntropyLoss()

# Localization
localization_bce = nn.BCEWithLogitsLoss()


# ==========================================================
# DICE LOSS
# ==========================================================

def dice_loss(
    prediction,
    target,
    smooth=1.0
):

    prediction = torch.sigmoid(
        prediction
    )

    prediction = prediction.view(
        prediction.size(0),
        -1
    )

    target = target.view(
        target.size(0),
        -1
    )

    intersection = (
        prediction * target
    ).sum(dim=1)

    dice = (
        2.0 * intersection + smooth
    ) / (
        prediction.sum(dim=1)
        +
        target.sum(dim=1)
        +
        smooth
    )

    return (
        1.0 - dice
    ).mean()


# ==========================================================
# OPTIMIZER
# ==========================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================================
# TRAINING
# ==========================================================

best_val_accuracy = 0.0


for epoch in range(EPOCHS):

    print()
    print("=" * 60)
    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )
    print("=" * 60)

    # ------------------------------------------------------
    # TRAIN MODE
    # ------------------------------------------------------

    model.train()

    train_total_loss = 0.0
    train_cls_loss = 0.0
    train_loc_loss = 0.0

    train_correct = 0
    train_total = 0

    for batch_index, (
        images,
        labels,
        masks
    ) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)
        masks = masks.to(device)

        # Clear gradients
        optimizer.zero_grad()

        # Forward pass
        class_output, localization_output = model(
            images
        )

        # Classification loss
        cls_loss = classification_loss(
            class_output,
            labels
        )

        # Localization BCE
        bce_loss = localization_bce(
            localization_output,
            masks
        )

        # Localization Dice
        d_loss = dice_loss(
            localization_output,
            masks
        )

        # Combined localization loss
        loc_loss = (
            bce_loss + d_loss
        )

        # Total loss
        total_loss = (
            cls_loss + loc_loss
        )

        # Backpropagation
        total_loss.backward()

        # Update model
        optimizer.step()

        # Statistics
        train_total_loss += (
            total_loss.item()
        )

        train_cls_loss += (
            cls_loss.item()
        )

        train_loc_loss += (
            loc_loss.item()
        )

        # Classification prediction
        predictions = torch.argmax(
            class_output,
            dim=1
        )

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += labels.size(0)

    # Training metrics

    train_accuracy = (
        100.0
        * train_correct
        / train_total
    )

    train_total_loss /= len(
        train_loader
    )

    train_cls_loss /= len(
        train_loader
    )

    train_loc_loss /= len(
        train_loader
    )


    # ------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------

    model.eval()

    val_total_loss = 0.0

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for (
            images,
            labels,
            masks
        ) in val_loader:

            images = images.to(device)
            labels = labels.to(device)
            masks = masks.to(device)

            # Forward pass
            class_output, localization_output = model(
                images
            )

            # Classification loss
            cls_loss = classification_loss(
                class_output,
                labels
            )

            # Localization losses
            bce_loss = localization_bce(
                localization_output,
                masks
            )

            d_loss = dice_loss(
                localization_output,
                masks
            )

            loc_loss = (
                bce_loss + d_loss
            )

            total_loss = (
                cls_loss + loc_loss
            )

            val_total_loss += (
                total_loss.item()
            )

            # Predictions
            predictions = torch.argmax(
                class_output,
                dim=1
            )

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += labels.size(0)


    # Validation metrics

    val_accuracy = (
        100.0
        * val_correct
        / val_total
    )

    val_loss = (
        val_total_loss
        / len(val_loader)
    )


    # ------------------------------------------------------
    # RESULTS
    # ------------------------------------------------------

    print()
    print(
        f"Train Total Loss : "
        f"{train_total_loss:.4f}"
    )

    print(
        f"Train Class Loss : "
        f"{train_cls_loss:.4f}"
    )

    print(
        f"Train Loc Loss   : "
        f"{train_loc_loss:.4f}"
    )

    print(
        f"Train Accuracy   : "
        f"{train_accuracy:.2f}%"
    )

    print(
        f"Val Loss         : "
        f"{val_loss:.4f}"
    )

    print(
        f"Val Accuracy     : "
        f"{val_accuracy:.2f}%"
    )


    # ------------------------------------------------------
    # SAVE BEST MODEL
    # ------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "val_accuracy":
                    val_accuracy
            },
            MODEL_PATH
        )

        print()
        print("BEST MODEL SAVED!")
        print(
            "Path:",
            MODEL_PATH
        )


# ==========================================================
# TRAINING COMPLETE
# ==========================================================

print()
print("=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy:.2f}%"
)

print()
print("Best model:")
print(MODEL_PATH)