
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

# Existing checkpoint Epoch 2 se resume hoga
TOTAL_EPOCHS = 5

# Fine-tuning learning rate
LEARNING_RATE = 0.0001

# Loss weight
LOCALIZATION_WEIGHT = 0.5

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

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

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "models",
    "deeptamper_spatial_best.pth"
)

os.makedirs(
    os.path.dirname(MODEL_PATH),
    exist_ok=True
)


# ==========================================================
# DEVICE
# ==========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("DEEPTAMPER RESUME TRAINING")
print("=" * 60)

print("Device:", device)

if device.type == "cpu":
    print("CPU training enabled.")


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

print("\nTrain samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

if len(train_dataset) == 0:
    raise RuntimeError("Training dataset is empty!")

if len(val_dataset) == 0:
    raise RuntimeError("Validation dataset is empty!")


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
# CLASSIFICATION LOSS
# ==========================================================

# Dataset class mapping:
# Real = 0
# Tampered = 1

# Training samples:
# Real = 5205
# Tampered = 3586

class_weights = torch.tensor(
    [0.845, 1.226],
    dtype=torch.float32,
    device=device
)

classification_loss = nn.CrossEntropyLoss(
    weight=class_weights
)


# ==========================================================
# LOCALIZATION LOSS
# ==========================================================

localization_bce = nn.BCEWithLogitsLoss()


def dice_loss(
    prediction,
    target,
    smooth=1.0
):

    prediction = torch.sigmoid(
        prediction
    )

    prediction = prediction.reshape(
        prediction.size(0),
        -1
    )

    target = target.reshape(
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
# LOAD CHECKPOINT
# ==========================================================

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Checkpoint not found:\n{MODEL_PATH}"
    )

print("\nLoading previous checkpoint...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

if "optimizer_state_dict" in checkpoint:

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

# IMPORTANT:
# Loading optimizer state can restore old learning rate.
# Therefore, set learning rate again after loading.

for param_group in optimizer.param_groups:

    param_group["lr"] = LEARNING_RATE


start_epoch = checkpoint.get(
    "epoch",
    2
)

best_val_accuracy = checkpoint.get(
    "val_accuracy",
    0.0
)

# New metric for class-balanced checkpoint selection
best_val_balanced_accuracy = checkpoint.get(
    "val_balanced_accuracy",
    0.0
)

print(
    "Previous epoch:",
    start_epoch
)

print(
    "Previous validation accuracy:",
    best_val_accuracy
)

print(
    "Fine-tuning learning rate:",
    LEARNING_RATE
)

print(
    "Resuming from epoch:",
    start_epoch + 1
)


# ==========================================================
# RESUME TRAINING
# ==========================================================

for epoch in range(
    start_epoch,
    TOTAL_EPOCHS
):

    print("\n" + "=" * 60)

    print(
        f"Epoch [{epoch + 1}/{TOTAL_EPOCHS}]"
    )

    print("=" * 60)


    # ======================================================
    # TRAINING
    # ======================================================

    model.train()

    train_total_loss = 0.0
    train_cls_loss = 0.0
    train_loc_loss = 0.0

    train_correct = 0
    train_total = 0

    train_real_correct = 0
    train_real_total = 0

    train_tampered_correct = 0
    train_tampered_total = 0


    for images, labels, masks in train_loader:

        images = images.to(device)
        labels = labels.to(device)
        masks = masks.to(device)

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

        loc_loss = (
            bce_loss + d_loss
        )

        # Combined loss
        loss = (
            cls_loss
            + LOCALIZATION_WEIGHT * loc_loss
        )

        # Backpropagation
        loss.backward()

        optimizer.step()


        # Loss statistics
        train_total_loss += loss.item()
        train_cls_loss += cls_loss.item()
        train_loc_loss += loc_loss.item()


        # Classification statistics
        predictions = torch.argmax(
            class_output,
            dim=1
        )

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += labels.size(0)


        # Real class statistics
        real_mask = labels == 0

        train_real_correct += (
            (predictions == labels)
            & real_mask
        ).sum().item()

        train_real_total += real_mask.sum().item()


        # Tampered class statistics
        tampered_mask = labels == 1

        train_tampered_correct += (
            (predictions == labels)
            & tampered_mask
        ).sum().item()

        train_tampered_total += (
            tampered_mask.sum().item()
        )


    # ======================================================
    # TRAIN METRICS
    # ======================================================

    train_accuracy = (
        100.0 * train_correct / train_total
    )

    train_real_recall = (
        100.0 * train_real_correct
        / max(train_real_total, 1)
    )

    train_tampered_recall = (
        100.0 * train_tampered_correct
        / max(train_tampered_total, 1)
    )

    train_total_loss /= len(train_loader)

    train_cls_loss /= len(train_loader)

    train_loc_loss /= len(train_loader)


    # ======================================================
    # VALIDATION
    # ======================================================

    model.eval()

    val_total_loss = 0.0

    val_correct = 0
    val_total = 0

    val_real_correct = 0
    val_real_total = 0

    val_tampered_correct = 0
    val_tampered_total = 0


    with torch.no_grad():

        for images, labels, masks in val_loader:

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

            # Localization loss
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

            # Combined validation loss
            loss = (
                cls_loss
                + LOCALIZATION_WEIGHT * loc_loss
            )

            val_total_loss += loss.item()


            # Classification predictions
            predictions = torch.argmax(
                class_output,
                dim=1
            )

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += labels.size(0)


            # Real class metrics
            real_mask = labels == 0

            val_real_correct += (
                (predictions == labels)
                & real_mask
            ).sum().item()

            val_real_total += real_mask.sum().item()


            # Tampered class metrics
            tampered_mask = labels == 1

            val_tampered_correct += (
                (predictions == labels)
                & tampered_mask
            ).sum().item()

            val_tampered_total += (
                tampered_mask.sum().item()
            )


    # ======================================================
    # VALIDATION METRICS
    # ======================================================

    val_accuracy = (
        100.0 * val_correct / val_total
    )

    val_real_recall = (
        100.0 * val_real_correct
        / max(val_real_total, 1)
    )

    val_tampered_recall = (
        100.0 * val_tampered_correct
        / max(val_tampered_total, 1)
    )

    val_balanced_accuracy = (
        val_real_recall
        + val_tampered_recall
    ) / 2.0

    val_loss = (
        val_total_loss / len(val_loader)
    )


    # ======================================================
    # PRINT RESULTS
    # ======================================================

    print("\nTRAIN RESULTS")

    print(
        f"Train Total Loss : {train_total_loss:.4f}"
    )

    print(
        f"Train Class Loss : {train_cls_loss:.4f}"
    )

    print(
        f"Train Loc Loss   : {train_loc_loss:.4f}"
    )

    print(
        f"Train Accuracy   : {train_accuracy:.2f}%"
    )

    print(
        f"Train Real Recall: {train_real_recall:.2f}%"
    )

    print(
        f"Train TP Recall  : {train_tampered_recall:.2f}%"
    )


    print("\nVALIDATION RESULTS")

    print(
        f"Val Loss         : {val_loss:.4f}"
    )

    print(
        f"Val Accuracy     : {val_accuracy:.2f}%"
    )

    print(
        f"Val Real Recall  : {val_real_recall:.2f}%"
    )

    print(
        f"Val TP Recall    : {val_tampered_recall:.2f}%"
    )

    print(
        f"Val Balanced Acc : {val_balanced_accuracy:.2f}%"
    )


    # ======================================================
    # SAVE BEST MODEL
    # ======================================================

    if (
        val_balanced_accuracy
        > best_val_balanced_accuracy
    ):

        best_val_accuracy = val_accuracy

        best_val_balanced_accuracy = (
            val_balanced_accuracy
        )

        torch.save(
            {
                "epoch": epoch + 1,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "val_accuracy":
                    val_accuracy,

                "val_balanced_accuracy":
                    val_balanced_accuracy
            },
            MODEL_PATH
        )

        print("\nBEST MODEL UPDATED!")

        print(
            "Saved at:",
            MODEL_PATH
        )

    else:

        print(
            "\nBest model remains unchanged."
        )


# ==========================================================
# TRAINING COMPLETE
# ==========================================================

print("\n" + "=" * 60)

print("RESUME TRAINING COMPLETED")

print("=" * 60)

print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy:.2f}%"
)

print(
    f"Best Balanced Accuracy: "
    f"{best_val_balanced_accuracy:.2f}%"
)

print("\nModel checkpoint:")

print(MODEL_PATH)
