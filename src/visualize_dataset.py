from pathlib import Path

import matplotlib.pyplot as plt
import torch

from dataset import CASIADataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


dataset = CASIADataset(
    PROCESSED_DIR,
    split="train"
)


# Find first tampered image
for i in range(len(dataset)):

    image, label, mask = dataset[i]

    if label.item() == 1:
        break


# Convert image tensor to H x W x C
image_display = image.permute(1, 2, 0).numpy()

# Convert mask tensor to H x W
mask_display = mask.squeeze(0).numpy()


plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(image_display)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(mask_display, cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(image_display)
plt.imshow(mask_display, alpha=0.5)
plt.title("Tampered Region")
plt.axis("off")

plt.tight_layout()
plt.show()