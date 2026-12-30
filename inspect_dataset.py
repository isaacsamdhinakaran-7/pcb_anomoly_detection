import pandas as pd
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

# Load dataset information
df = pd.read_csv("dataset/VisA/pcb1/image_anno.csv")

# Select first defective PCB image
row = df[df["label"] != "normal"].iloc[0]

# Construct image and mask paths
root = Path("dataset/VisA")
image_path = root / row["image"]
mask_path = root / row["mask"]

# Read image and mask
image = cv2.imread(str(image_path))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

# Display image and mask
# Create defect overlay
overlay = image.copy()
overlay[mask > 0] = [255, 0, 0]

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original PCB")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(mask, cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title("Defect Highlighted in Red")
plt.axis("off")

plt.tight_layout()
plt.show()