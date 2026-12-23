# Akashdeep Gangatkar Madhusudhan
# CS 5330 Project 5 - Task 1: load the trained network and run it on the first test examples

# import statements
import sys
import torch
import torchvision
import matplotlib.pyplot as plt
from task1_train import MyNetwork, DATA_DIR, MODEL_PATH, OUT_DIR


# loads the trained network from file and puts it in evaluation mode
def load_model(path=MODEL_PATH):
    model = MyNetwork()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


# returns the first n test images and labels (test set is not shuffled)
def first_test_examples(n=10):
    tf = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test = torchvision.datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    loader = torch.utils.data.DataLoader(test, batch_size=n, shuffle=False)
    return next(iter(loader))


# prints the 10 outputs, the predicted index and the true label for each example
def print_results(outputs, labels):
    for i in range(len(labels)):
        values = " ".join(f"{v:6.2f}" for v in outputs[i].tolist())
        pred = outputs[i].argmax().item()
        print(f"Example {i + 1:2d}: [{values}]  predicted: {pred}  label: {labels[i].item()}")


# plots the first 9 digits in a 3x3 grid with the prediction above each one
def plot_predictions(images, preds):
    plt.figure(figsize=(6, 6))
    for i in range(9):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i][0], cmap="gray")
        plt.title(f"Prediction: {preds[i].item()}")
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task1_predictions.png", dpi=150)
    plt.close()


# main function: runs the saved network on the first 10 test examples
def main(argv):
    model = load_model()
    images, labels = first_test_examples(10)
    with torch.no_grad():
        outputs = model(images)
    print_results(outputs, labels)
    plot_predictions(images, outputs.argmax(dim=1))


if __name__ == "__main__":
    main(sys.argv)
