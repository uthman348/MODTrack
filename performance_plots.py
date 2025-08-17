import os
from PIL import Image
import matplotlib.pyplot as plt

# Path to YOLOv8 training results
results_dir = "runs/detect/train"

# List of common training plots YOLOv8 generates
plot_files = [
    "results.png",
    "confusion_matrix.png",
    "F1_curve.png",
    "PR_curve.png",
    "P_curve.png",
    "R_curve.png"
]

# Load and display each plot
for file in plot_files:
    path = os.path.join(results_dir, file)
    if os.path.exists(path):
        img = Image.open(path)
        plt.figure(figsize=(10, 6))
        plt.imshow(img)
        plt.axis('off')
        plt.title(file.replace("_", " ").replace(".png", "").title())
        plt.show()
    else:
        print(f"❌ Not found: {path}")
