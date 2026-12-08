import torch
import matplotlib.pyplot as plt

from src.model import CNNModel
from src.dataset_loader import test_loader, test_dataset


def predict_sample():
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

    images, labels = next(iter(test_loader))

    image = images[0].unsqueeze(0).to(device)
    actual_label = labels[0].item()

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_label = torch.max(
            probabilities, dim=1
        )

    predicted_label = predicted_label.item()
    confidence = confidence.item() * 100

    classes = test_dataset.classes

    actual_character = classes[actual_label]
    predicted_character = classes[predicted_label]

    print("Actual Character:", actual_character)
    print("Predicted Character:", predicted_character)
    print(f"Confidence: {confidence:.2f}%")

    plt.imshow(images[0].squeeze().T, cmap="gray")
    plt.title(
        f"Actual: {actual_character} | "
        f"Predicted: {predicted_character}"
    )
    plt.axis("off")

    plt.savefig("outputs/sample_prediction.png")
    plt.show()


if __name__ == "__main__":
    predict_sample()