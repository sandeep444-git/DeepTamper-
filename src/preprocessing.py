import cv2
import numpy as np
from PIL import Image

IMAGE_SIZE = (224, 224)


def load_image(image_path):
    """
    Load image using OpenCV and convert BGR to RGB.
    """
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


def preprocess_image(image_path):
    """
    Resize image to 224x224 and normalize pixel values.
    """
    image = load_image(image_path)

    image = cv2.resize(image, IMAGE_SIZE)

    image = image.astype(np.float32) / 255.0

    return image


def save_preprocessed(image, output_path):
    """
    Save preprocessed image.
    """
    image = (image * 255).astype(np.uint8)

    image = Image.fromarray(image)

    image.save(output_path)


if __name__ == "__main__":
    print("DeepTamper preprocessing module loaded successfully.")