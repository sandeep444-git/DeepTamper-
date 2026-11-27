import torch
import torch.nn as nn


class DeepTamperSpatial(nn.Module):

    def __init__(self):
        super().__init__()

        # ==========================================
        # SPATIAL FEATURE EXTRACTOR
        # ==========================================

        self.encoder = nn.Sequential(

            # 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 112 -> 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 28 -> 14
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # ==========================================
        # CLASSIFICATION BRANCH
        # ==========================================

        self.classifier = nn.Sequential(

            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),

            nn.Linear(256, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 2)
        )

        # ==========================================
        # LOCALIZATION BRANCH
        # ==========================================

        self.localization = nn.Sequential(

            nn.Conv2d(
                256,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv2d(
                128,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv2d(
                64,
                1,
                kernel_size=1
            ),

            nn.Upsample(
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )
        )

    def forward(self, x):

        # Extract spatial features
        features = self.encoder(x)

        # Classification
        classification = self.classifier(features)

        # Localization
        localization = self.localization(features)

        return classification, localization


# ==========================================
# MODEL TEST
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("DEEPTAMPER SPATIAL MODEL TEST")
    print("=" * 50)

    model = DeepTamperSpatial()

    dummy_input = torch.randn(
        2,
        3,
        224,
        224
    )

    classification, localization = model(
        dummy_input
    )

    print("Input shape:")
    print(dummy_input.shape)

    print("\nClassification output:")
    print(classification.shape)

    print("\nLocalization output:")
    print(localization.shape)

    print("\nModel test successful!")

    print("\nOutput meaning:")
    print("Classification: [batch, 2]")
    print("Localization:   [batch, 1, 224, 224]")