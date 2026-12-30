import cv2
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load one normal PCB image
df = pd.read_csv("dataset/VisA/pcb1/image_anno.csv")

row = df[df["label"] == "normal"].iloc[0]

image_path = Path("dataset/VisA") / row["image"]

image = cv2.imread(str(image_path))
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian blur
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Detect edges
edges = cv2.Canny(blurred, 50, 150)

# Display results
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original PCB")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(edges, cmap="gray")
plt.title("Detected PCB Edges")
plt.axis("off")

plt.tight_layout()
plt.show()
