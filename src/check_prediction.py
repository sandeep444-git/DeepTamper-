
import torch
import numpy as np
from pathlib import Path
from PIL import Image

from dataset import CASIADataset
from models.deeptamper_spatial import DeepTamperSpatial

device = torch.device("cpu")

TEST_DIR = Path("data/processed/test")
MODEL_PATH = Path("outputs/models/deeptamper_spatial_best.pth")

dataset = CASIADataset(TEST_DIR)

checkpoint = torch.load(MODEL_PATH, map_location=device)

model = DeepTamperSpatial().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Find first tampered image
index = next(i for i, item in enumerate(dataset) if item[1].item() == 1)

image, label, mask = dataset[index]

with torch.no_grad():
    image = image.unsqueeze(0).to(device)
    classification, localization = model(image)
    probability = torch.sigmoid(localization)[0, 0]

pred = probability.numpy()
target = mask.squeeze(0).numpy()

print("\n--- PREDICTION CHECK ---")
print("Image index:", index)
print("Label:", label.item())
print("Prediction probability min:", pred.min())
print("Prediction probability max:", pred.max())
print("Prediction probability mean:", pred.mean())
print("Predicted tampered pixels:", np.sum(pred >= 0.5))
print("Actual tampered pixels:", np.sum(target >= 0.5))

Image.fromarray((pred * 255).astype(np.uint8)).save(
    "outputs/plots/prediction_check.png"
)

print("\nPrediction heatmap saved successfully!")
