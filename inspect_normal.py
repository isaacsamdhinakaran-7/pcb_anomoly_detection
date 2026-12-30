import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("dataset/VisA/pcb1/image_anno.csv")

normal = df[df["label"] == "normal"].head(4)

root = Path("dataset/VisA")

plt.figure(figsize=(12, 10))

for i, (_, row) in enumerate(normal.iterrows()):

    path = root / row["image"]

    image = cv2.imread(str(path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.subplot(2, 2, i + 1)
    plt.imshow(image)
    plt.title(f"Normal PCB {i + 1}")
    plt.axis("off")

plt.tight_layout()
plt.show()