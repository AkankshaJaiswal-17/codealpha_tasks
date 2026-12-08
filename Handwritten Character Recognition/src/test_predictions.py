import torch
import matplotlib.pyplot as plt

from src.model import CNNModel
from src.dataset_loader import test_dataset


def test_multiple_predictions():

    device = torch.device("cpu")

    model = CNNModel(num_classes=47)

    model.load_state_dict(
        torch.load(
            "models/emnist_cnn.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.to(device)
    model.eval()

    classes = test_dataset.classes

    total_correct = 0
    total_samples = 12

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))

    for index, ax in enumerate(axes.flat):

        image, actual_label = test_dataset[index]

        with torch.no_grad():
            output = model(image.unsqueeze(0).to(device))
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = probabilities.max(dim=1)

        actual = classes[actual_label]
        prediction = classes[predicted.item()]
        confidence = confidence.item() * 100

        if actual == prediction:
            total_correct += 1

        print(
            f"Sample {index + 1}: "
            f"Actual={actual}, "
            f"Predicted={prediction}, "
            f"Confidence={confidence:.2f}%"
        )

        ax.imshow(image.squeeze().T, cmap="gray")
        ax.set_title(
            f"Actual: {actual} | Predicted: {prediction}"
        )
        ax.axis("off")

    accuracy = (total_correct / total_samples) * 100

    print("\nCorrect Predictions:", total_correct)
    print("Total Samples:", total_samples)
    print(f"Sample Accuracy: {accuracy:.2f}%")

    plt.tight_layout()
    plt.savefig("outputs/multiple_predictions.png")
    plt.show()


if __name__ == "__main__":
    test_multiple_predictions()