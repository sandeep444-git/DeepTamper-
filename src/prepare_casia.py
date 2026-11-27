from pathlib import Path
import shutil
import random


# =========================
# PATHS
# =========================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "CASIA2"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

AU_DIR = RAW_DIR / "Au"
TP_DIR = RAW_DIR / "Tp"
GT_DIR = RAW_DIR / "Gt"


# =========================
# SETTINGS
# =========================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42

random.seed(SEED)


# =========================
# CREATE OUTPUT FOLDERS
# =========================

for split in ["train", "val", "test"]:

    (OUTPUT_DIR / split / "real").mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT_DIR / split / "tampered").mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT_DIR / split / "masks").mkdir(
        parents=True,
        exist_ok=True
    )


# =========================
# GET AUTHENTIC IMAGES
# =========================

real_images = [
    file
    for file in AU_DIR.iterdir()
    if file.is_file()
    and file.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]
]


# =========================
# GET TAMPERED IMAGES
# =========================

tampered_images = [
    file
    for file in TP_DIR.iterdir()
    if file.is_file()
    and file.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]
]


# =========================
# CREATE IMAGE-MASK PAIRS
# =========================

pairs = []

for image_path in tampered_images:

    image_id = image_path.stem

    # Groundtruth names may have Tp_S/Tp_D
    # differences, therefore use final numeric ID.

    parts = image_id.split("_")

    numeric_id = parts[-1]

    matching_masks = list(GT_DIR.glob(f"*_{numeric_id}_gt*.png"))

    if len(matching_masks) == 0:
        print(f"WARNING: Mask not found for {image_path.name}")
        continue

    mask_path = matching_masks[0]

    pairs.append((image_path, mask_path))


# =========================
# SHUFFLE
# =========================

random.shuffle(real_images)
random.shuffle(pairs)


# =========================
# SPLIT FUNCTION
# =========================

def split_data(items):

    total = len(items)

    train_end = int(total * TRAIN_RATIO)

    val_end = train_end + int(total * VAL_RATIO)

    train = items[:train_end]

    val = items[train_end:val_end]

    test = items[val_end:]

    return train, val, test


real_train, real_val, real_test = split_data(real_images)

tampered_train, tampered_val, tampered_test = split_data(pairs)


# =========================
# COPY REAL IMAGES
# =========================

def copy_real(images, split):

    destination = OUTPUT_DIR / split / "real"

    for image in images:

        shutil.copy2(
            image,
            destination / image.name
        )


# =========================
# COPY TAMPERED + MASKS
# =========================

def copy_tampered(pairs, split):

    image_destination = OUTPUT_DIR / split / "tampered"

    mask_destination = OUTPUT_DIR / split / "masks"

    for image, mask in pairs:

        shutil.copy2(
            image,
            image_destination / image.name
        )

        shutil.copy2(
            mask,
            mask_destination / mask.name
        )


# =========================
# COPY DATA
# =========================

copy_real(real_train, "train")
copy_real(real_val, "val")
copy_real(real_test, "test")

copy_tampered(tampered_train, "train")
copy_tampered(tampered_val, "val")
copy_tampered(tampered_test, "test")


# =========================
# SUMMARY
# =========================

print()
print("=" * 50)
print("CASIA DATASET PREPARATION COMPLETE")
print("=" * 50)

print()
print("REAL IMAGES")
print(f"Train: {len(real_train)}")
print(f"Validation: {len(real_val)}")
print(f"Test: {len(real_test)}")

print()
print("TAMPERED IMAGES")
print(f"Train: {len(tampered_train)}")
print(f"Validation: {len(tampered_val)}")
print(f"Test: {len(tampered_test)}")

print()
print(f"Total real: {len(real_images)}")
print(f"Total tampered: {len(pairs)}")

print()
print("Output folder:")
print(OUTPUT_DIR)