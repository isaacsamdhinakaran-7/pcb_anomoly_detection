import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("dataset/VisA/pcb1/image_anno.csv")

row = df[df["label"] == "normal"].iloc[0]

image_path = Path("dataset/VisA") / row["image"]

image = cv2.imread(str(image_path))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

height, width = image.shape[:2]

plt.figure(figsize=(12, 8))
plt.imshow(image)

# Draw horizontal and vertical grid lines
for x in range(0, width, width // 4):
    plt.axvline(x, color="yellow", linewidth=1)

for y in range(0, height, height // 4):
    plt.axhline(y, color="yellow", linewidth=1)

plt.title("PCB Structural Region Inspection")
plt.show()