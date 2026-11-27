
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

from dataset import CASIADataset
from models.deeptamper_spatial import DeepTamperSpatial

device = torch.device("cpu")

TEST_DIR = Path("data/processed/test")
MODEL_PATH = Path("outputs/models/deeptamper_spatial_best.pth")

dataset = CASIADataset(TEST_DIR)
loader = DataLoader(dataset, batch_size=1, shuffle=False)

model = DeepTamperSpatial().to(device)

checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

thresholds = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

results = {
    t: {"iou": [], "dice": [], "predicted_pixels": []}
    for t in thresholds
}

with torch.no_grad():
    for images, labels, masks in loader:

        if labels.item() != 1:
            continue

        images = images.to(device)
        probabilities = torch.sigmoid(model(images)[1])[0, 0].cpu().numpy()
        target = masks[0, 0].numpy() >= 0.5

        for t in thresholds:
            prediction = probabilities >= t

            intersection = np.logical_and(prediction, target).sum()
            union = np.logical_or(prediction, target).sum()

            iou = intersection / union if union > 0 else 0

            denominator = prediction.sum() + target.sum()
            dice = (2 * intersection / denominator
                    if denominator > 0 else 0)

            results[t]["iou"].append(iou)
            results[t]["dice"].append(dice)
            results[t]["predicted_pixels"].append(prediction.sum())

print("\n========== THRESHOLD COMPARISON ==========")

for t in thresholds:
    r = results[t]

    print(f"\nThreshold: {t}")
    print(f"Mean IoU : {np.mean(r['iou']) * 100:.2f}%")
    print(f"Mean Dice: {np.mean(r['dice']) * 100:.2f}%")
    print(f"Avg predicted pixels: {np.mean(r['predicted_pixels']):.0f}")

print("\nThreshold testing completed!")
