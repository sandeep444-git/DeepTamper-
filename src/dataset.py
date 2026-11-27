import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_SIZE = (224, 224)


class CASIADataset(Dataset):

    def __init__(self, root_dir):

        self.root_dir = Path(root_dir)

        self.real_dir = self.root_dir / "real"
        self.tampered_dir = self.root_dir / "tampered"
        self.mask_dir = self.root_dir / "masks"

        self.samples = []

        # =========================
        # REAL IMAGES
        # =========================
        if self.real_dir.exists():

            for image_path in self.real_dir.iterdir():

                if image_path.suffix.lower() in [
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".bmp",
                    ".tif",
                    ".tiff"
                ]:

                    self.samples.append(
                        (image_path, 0, None)
                    )

        # =========================
        # TAMPERED IMAGES
        # =========================
        if self.tampered_dir.exists():

            for image_path in self.tampered_dir.iterdir():

                if image_path.suffix.lower() not in [
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".bmp",
                    ".tif",
                    ".tiff"
                ]:
                    continue

                # Example:
                # Au_ani_00001.jpg
                # Tp_S_NRN_S_N_arc00001_00001.tif
                #
                # Last numeric part is used
                # to find corresponding ground truth.

                numeric_id = image_path.stem.split("_")[-1]

                mask_path = None

                possible_masks = list(
                    self.mask_dir.glob(
                        f"*_{numeric_id}_gt*"
                    )
                )

                if len(possible_masks) > 0:
                    mask_path = possible_masks[0]

                if mask_path is not None:

                    self.samples.append(
                        (
                            image_path,
                            1,
                            mask_path
                        )
                    )

        print(
            f"Loaded {len(self.samples)} samples from "
            f"{self.root_dir}"
        )

    # =========================
    # LENGTH
    # =========================
    def __len__(self):

        return len(self.samples)

    # =========================
    # GET ITEM
    # =========================
    def __getitem__(self, index):

        image_path, label, mask_path = self.samples[index]

        # =========================
        # LOAD IMAGE
        # =========================
        image = cv2.imread(
            str(image_path)
        )

        if image is None:

            raise RuntimeError(
                f"Could not read image: {image_path}"
            )

        # BGR → RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Resize
        image = cv2.resize(
            image,
            IMAGE_SIZE,
            interpolation=cv2.INTER_LINEAR
        )

        # Convert to float
        image = image.astype(
            np.float32
        ) / 255.0

        # HWC → CHW
        image = np.transpose(
            image,
            (2, 0, 1)
        )

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        # =========================
        # LOAD MASK
        # =========================

        if label == 1 and mask_path is not None:

            mask = cv2.imread(
                str(mask_path),
                cv2.IMREAD_GRAYSCALE
            )

            if mask is None:

                raise RuntimeError(
                    f"Could not read mask: {mask_path}"
                )

            mask = cv2.resize(
                mask,
                IMAGE_SIZE,
                interpolation=cv2.INTER_NEAREST
            )

            # Binary mask
            mask = (
                mask > 0
            ).astype(np.float32)

        else:

            # Real image → no tampered region
            mask = np.zeros(
                IMAGE_SIZE,
                dtype=np.float32
            )

        # H,W → 1,H,W
        mask = np.expand_dims(
            mask,
            axis=0
        )

        mask = torch.tensor(
            mask,
            dtype=torch.float32
        )

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return image, label, mask


# ==========================================================
# TEST DATASET
# ==========================================================

if __name__ == "__main__":

    PROJECT_ROOT = Path(
        __file__
    ).resolve().parent.parent

    TRAIN_DIR = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "train"
    )

    VAL_DIR = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "val"
    )

    TEST_DIR = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "test"
    )

    print("=" * 60)
    print("CASIA DATASET TEST")
    print("=" * 60)

    train_dataset = CASIADataset(
        TRAIN_DIR
    )

    val_dataset = CASIADataset(
        VAL_DIR
    )

    test_dataset = CASIADataset(
        TEST_DIR
    )

    print()
    print(
        "Train samples:",
        len(train_dataset)
    )

    print(
        "Validation samples:",
        len(val_dataset)
    )

    print(
        "Test samples:",
        len(test_dataset)
    )

    if len(train_dataset) > 0:

        image, label, mask = train_dataset[0]

        print()
        print("First sample:")
        print("Image shape:", image.shape)
        print("Label:", label.item())
        print("Mask shape:", mask.shape)
        print(
            "Image range:",
            image.min().item(),
            "to",
            image.max().item()
        )
        print(
            "Mask range:",
            mask.min().item(),
            "to",
            mask.max().item()
        )

    print()
    print("Dataset test completed successfully!")