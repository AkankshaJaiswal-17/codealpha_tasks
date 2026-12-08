import json
from pathlib import Path
import matplotlib.pyplot as plt

project_dir = Path(__file__).resolve().parent.parent

history_path = project_dir / "outputs" / "training_history.json"
output_path = project_dir / "outputs" / "training_performance.png"

with open(history_path, "r") as file:
    history = json.load(file)

epochs = range(1, len(history["loss"]) + 1)

plt.figure(figsize=(12, 5))

# Loss graph
plt.subplot(1, 2, 1)
plt.plot(epochs, history["loss"], marker="o")
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)

# Accuracy graph
plt.subplot(1, 2, 2)
plt.plot(epochs, history["accuracy"], marker="o")
plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.grid(True)

plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.close()

print("Training performance graph saved:", output_path)