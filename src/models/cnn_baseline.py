import torch
import torch.nn as nn


class CNNBaseline(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ==============================
# MODEL TEST
# ==============================

if __name__ == "__main__":

    print("Starting CNN model test...")

    model = CNNBaseline()

    dummy_input = torch.randn(2, 3, 224, 224)

    output = model(dummy_input)

    print("Model test successful!")
    print("Input shape :", dummy_input.shape)
    print("Output shape:", output.shape)

    print("\nClasses:")
    print("0 = Real")
    print("1 = Tampered")