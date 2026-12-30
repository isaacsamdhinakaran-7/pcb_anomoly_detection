import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Reproducibility
rng = np.random.default_rng(42)

# Load dataset
df = pd.read_csv("dataset/VisA/pcb1/image_anno.csv")
root = Path("dataset/VisA")

normal_rows = df[df["label"] == "normal"].reset_index(drop=True)

# Select two normal PCB images
image = cv2.imread(str(root / normal_rows.iloc[0]["image"]))
texture = cv2.imread(str(root / normal_rows.iloc[1]["image"]))

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
texture = cv2.cvtColor(texture, cv2.COLOR_BGR2RGB)

height, width = image.shape[:2]
texture = cv2.resize(texture, (width, height))

# Generate random defect location and size
center_x = int(rng.integers(80, width - 80))
center_y = int(rng.integers(80, height - 80))

radius = int(rng.integers(25, 65))

# Create irregular defect mask
mask = np.zeros((height, width), dtype=np.uint8)

angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
radii = rng.integers(radius // 2, radius, size=16)

points = []

for angle, r in zip(angles, radii):
    x = int(center_x + r * np.cos(angle))
    y = int(center_y + r * np.sin(angle))
    points.append([x, y])

points = np.array(points, dtype=np.int32)

cv2.fillPoly(mask, [points], 255)

# Blend texture into defect region
alpha = 0.7

blended = cv2.addWeighted(image, 1 - alpha, texture, alpha, 0)

synthetic = image.copy()
synthetic[mask > 0] = blended[mask > 0]

# Save results
output_dir = Path("synthetic_defects/random")
output_dir.mkdir(parents=True, exist_ok=True)

cv2.imwrite(
    str(output_dir / "synthetic_image.png"),
    cv2.cvtColor(synthetic, cv2.COLOR_RGB2BGR)
)

cv2.imwrite(str(output_dir / "synthetic_mask.png"), mask)

# Display
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original PCB")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(synthetic)
plt.title("Random Synthetic Defect")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(mask, cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.tight_layout()
plt.show()