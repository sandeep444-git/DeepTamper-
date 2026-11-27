
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

from dataset import CASIADataset
from models.deeptamper_spatial import DeepTamperSpatial


# Setup
device = torch.device("cpu")

TEST_DIR = Path("data/processed/test")
MODEL_PATH = Path("outputs/models/deeptamper_spatial_best.pth")

dataset = CASIADataset(TEST_DIR)

# Batch size 1, CPU-friendly
loader = DataLoader(dataset, batch_size=1, shuffle=False)

# Load model
model = DeepTamperSpatial().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

threshold = 0.05

iou_scores = []
dice_scores = []

count = 0

print("\n========== MULTIPLE IMAGE TEST ==========")

with torch.no_grad():

    for images, labels, masks in loader:

        # Only tampered images
        if labels.item() != 1:
            continue

        images = images.to(device)

        classification, localization = model(images)

        probabilities = torch.sigmoid(
            localization
        )[0, 0].cpu().numpy()

        prediction = probabilities >= threshold

        target = masks[0, 0].numpy() >= 0.5

        intersection = np.logical_and(
            prediction, target
        ).sum()

        union = np.logical_or(
            prediction, target
        ).sum()

        iou = intersection / union if union > 0 else 0

        denominator = prediction.sum() + target.sum()

        dice = (
            2 * intersection / denominator
            if denominator > 0 else 0
        )

        iou_scores.append(iou)
        dice_scores.append(dice)

        count += 1

        print(
            f"Image {count:02d} | "
            f"IoU: {iou * 100:.2f}% | "
            f"Dice: {dice * 100:.2f}%"
        )

        if count == 10:
            break


print("\n========== FINAL RESULTS ==========")

print("Images tested:", count)

print(
    f"Average IoU : "
    f"{np.mean(iou_scores) * 100:.2f}%"
)

print(
    f"Average Dice: "
    f"{np.mean(dice_scores) * 100:.2f}%"
)

print("\nTesting completed successfully!")
