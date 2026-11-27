
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from dataset import CASIADataset
from models.deeptamper_spatial import DeepTamperSpatial


# 1. Setup
device = torch.device("cpu")

TEST_DIR = Path("data/processed/test")
MODEL_PATH = Path("outputs/models/deeptamper_spatial_best.pth")
OUTPUT_DIR = Path("outputs/plots")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load test dataset
dataset = CASIADataset(TEST_DIR)

# Select first tampered image
index = next(
    i for i, item in enumerate(dataset)
    if item[1].item() == 1
)

image, label, mask = dataset[index]


# 3. Load trained model
model = DeepTamperSpatial().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# 4. Generate prediction
with torch.no_grad():

    input_image = image.unsqueeze(0).to(device)

    classification, localization = model(input_image)

    probabilities = torch.sigmoid(
        localization
    )[0, 0].cpu().numpy()


# 5. Prepare images
original = image.permute(1, 2, 0).numpy()

ground_truth = mask.squeeze(0).numpy()

threshold = 0.05

predicted = probabilities >= threshold


# 6. Calculate IoU and Dice
intersection = np.logical_and(
    predicted, ground_truth >= 0.5
).sum()

union = np.logical_or(
    predicted, ground_truth >= 0.5
).sum()

iou = intersection / union if union > 0 else 0

denominator = predicted.sum() + (ground_truth >= 0.5).sum()

dice = (
    2 * intersection / denominator
    if denominator > 0 else 0
)


# 7. Display results
plt.figure(figsize=(16, 6))

# Original image
plt.subplot(1, 3, 1)
plt.imshow(original)
plt.title("Original Image")
plt.axis("off")


# Ground truth
plt.subplot(1, 3, 2)
plt.imshow(ground_truth, cmap="gray", vmin=0, vmax=1)
plt.title("Ground Truth Mask")
plt.axis("off")


# Predicted mask overlay
plt.subplot(1, 3, 3)
plt.imshow(original)

overlay = np.ma.masked_where(
    ~predicted,
    predicted.astype(float)
)

plt.imshow(
    overlay,
    cmap="Reds",
    alpha=0.75,
    vmin=0,
    vmax=1
)

plt.title(f"Predicted Region (Threshold={threshold})")
plt.axis("off")


plt.tight_layout()

# Save result
save_path = OUTPUT_DIR / "deeptamper_visual_result.png"

plt.savefig(
    save_path,
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# 8. Print metrics
print("\n========== VISUALIZATION RESULTS ==========")

print("Image label:", label.item())
print("Prediction threshold:", threshold)
print("Predicted tampered pixels:", predicted.sum())
print("Actual tampered pixels:", (ground_truth >= 0.5).sum())

print(f"IoU  : {iou * 100:.2f}%")
print(f"Dice : {dice * 100:.2f}%")

print("\nImage saved at:", save_path)
print("\nVisualization completed successfully!")
