import cv2
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)

# Load normal PCB images
df = pd.read_csv("dataset/VisA/pcb1/image_anno.csv")
root = Path("dataset/VisA")

normal_rows = df[df["label"] == "normal"].reset_index(drop=True)

# Output directory
output_dir = Path("synthetic_defects/random_batch")
output_dir.mkdir(parents=True, exist_ok=True)

# Generate 10 synthetic samples
for i in range(10):

    # Select base PCB and texture images
    base_idx = int(rng.integers(0, len(normal_rows)))
    texture_idx = int(rng.integers(0, len(normal_rows)))

    image = cv2.imread(str(root / normal_rows.iloc[base_idx]["image"]))
    texture = cv2.imread(str(root / normal_rows.iloc[texture_idx]["image"]))

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    texture = cv2.cvtColor(texture, cv2.COLOR_BGR2RGB)

    height, width = image.shape[:2]
    texture = cv2.resize(texture, (width, height))

    # Random defect position and size
    center_x = int(rng.integers(80, width - 80))
    center_y = int(rng.integers(80, height - 80))
    radius = int(rng.integers(25, 65))

    # Create irregular mask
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

    # Blend texture
    blended = cv2.addWeighted(image, 0.3, texture, 0.7, 0)

    synthetic = image.copy()
    synthetic[mask > 0] = blended[mask > 0]

    # Save images and masks
    cv2.imwrite(
        str(output_dir / f"synthetic_{i:03d}.png"),
        cv2.cvtColor(synthetic, cv2.COLOR_RGB2BGR)
    )

    cv2.imwrite(
        str(output_dir / f"mask_{i:03d}.png"),
        mask
    )

    print(f"Generated sample {i + 1}/10")

print("\nGeneration completed!")