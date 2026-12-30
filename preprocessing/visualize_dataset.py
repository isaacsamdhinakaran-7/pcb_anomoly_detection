import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Dataset location
root = Path("dataset/VisA")

# 2. Read the annotation CSV file
df = pd.read_csv(root / "pcb1/image_anno.csv")

# 3. Select the first defective PCB image
row = df[df["label"] != "normal"].iloc[0]

# 4. Load the PCB image
image_path = root / row["image"]
image = cv2.imread(str(image_path))

# 5. Load its ground-truth defect mask
mask_path = root / row["mask"]
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

# 6. Convert image from BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 7. Display PCB image and defect mask
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title(f"PCB Image - {row['label']}")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask, cmap="gray")
plt.title("Ground Truth Defect Mask")
plt.axis("off")

print("Defect type:", row["label"])
print("Image shape:", image.shape)
print("Mask shape:", mask.shape)
print("Mask pixel values:", set(mask.flatten()))

plt.tight_layout()
plt.show()
