
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from dataset import CASIADataset
from models.deeptamper_spatial import DeepTamperSpatial


# ==========================================
# PATHS AND SETTINGS
# ==========================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TEST_DIR = os.path.join(
    PROJECT_ROOT, "data", "processed", "test"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "models",
    "deeptamper_spatial_best.pth"
)

PLOT_DIR = os.path.join(
    PROJECT_ROOT, "outputs", "plots"
)

os.makedirs(PLOT_DIR, exist_ok=True)

BATCH_SIZE = 8

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# LOAD DATASET
# ==========================================

print("=" * 55)
print("DEEPTAMPER TEST EVALUATION")
print("=" * 55)

test_dataset = CASIADataset(TEST_DIR)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test samples:", len(test_dataset))


# ==========================================
# LOAD MODEL
# ==========================================

model = DeepTamperSpatial().to(device)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Saved model loaded successfully!")

if "epoch" in checkpoint:
    print("Best model epoch:", checkpoint["epoch"])

if "val_accuracy" in checkpoint:
    print(
        "Best validation accuracy:",
        f'{checkpoint["val_accuracy"]:.2f}%'
    )


# ==========================================
# TEST PREDICTIONS
# ==========================================

all_labels = []
all_predictions = []

localization_ious = []
localization_dices = []

with torch.no_grad():

    for images, labels, masks in test_loader:

        images = images.to(device)
        masks = masks.to(device)

        class_output, localization_output = model(images)

        predictions = torch.argmax(
            class_output, dim=1
        )

        all_labels.extend(labels.numpy().tolist())
        all_predictions.extend(predictions.cpu().numpy().tolist())

        # Localization prediction
        predicted_masks = (
            torch.sigmoid(localization_output) >= 0.5
        ).float()

        # Evaluate localization on tampered images only
        for i in range(len(labels)):

            if labels[i].item() != 1:
                continue

            pred = predicted_masks[i].view(-1)
            target = (masks[i] >= 0.5).float().view(-1)

            intersection = (pred * target).sum().item()

            union = (
                pred.sum().item()
                + target.sum().item()
                - intersection
            )

            dice_denominator = (
                pred.sum().item()
                + target.sum().item()
            )

            iou = (
                intersection / union
                if union > 0 else 0.0
            )

            dice = (
                2 * intersection / dice_denominator
                if dice_denominator > 0 else 0.0
            )

            localization_ious.append(iou)
            localization_dices.append(dice)


# ==========================================
# CLASSIFICATION METRICS
# ==========================================

accuracy = accuracy_score(
    all_labels, all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)


print("\n" + "=" * 55)
print("CLASSIFICATION RESULTS")
print("=" * 55)

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")


print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=["Real", "Tampered"],
        zero_division=0
    )
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)

print("Confusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Real", "Tampered"]
)

fig, ax = plt.subplots(figsize=(7, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("DeepTamper - Confusion Matrix")
plt.tight_layout()

confusion_path = os.path.join(
    PLOT_DIR,
    "deeptamper_confusion_matrix.png"
)

plt.savefig(
    confusion_path,
    dpi=300
)

plt.show()

print("\nConfusion matrix saved:")
print(confusion_path)


# ==========================================
# LOCALIZATION RESULTS
# ==========================================

print("\n" + "=" * 55)
print("TAMPER LOCALIZATION RESULTS")
print("=" * 55)

if localization_ious:

    mean_iou = np.mean(localization_ious)
    mean_dice = np.mean(localization_dices)

    print(
        f"Mean IoU  : {mean_iou * 100:.2f}%"
    )

    print(
        f"Mean Dice : {mean_dice * 100:.2f}%"
    )

    print(
        "Tampered images evaluated:",
        len(localization_ious)
    )

else:

    print("No tampered test masks found.")


print("\n" + "=" * 55)
print("EVALUATION COMPLETED")
print("=" * 55)
