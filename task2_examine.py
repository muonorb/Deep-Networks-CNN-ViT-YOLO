# Akashdeep Gangatkar Madhusudhan
# CS 5330 Project 5 - Task 2: examine the trained network (first layer filters and their effect)

# import statements
import sys
import cv2
import torch
import torchvision
import matplotlib.pyplot as plt
from task1_test import load_model
from task1_train import DATA_DIR, OUT_DIR


# prints the shape of the conv1 weights and every 5x5 filter
def print_filters(weights):
    print(f"\nconv1 weight shape: {tuple(weights.shape)}")
    for i in range(weights.shape[0]):
        print(f"\nFilter {i}:")
        for row in weights[i, 0]:
            print(" ".join(f"{v:6.3f}" for v in row.tolist()))


# plots the ten conv1 filters in a 3x4 grid
def plot_filters(weights):
    plt.figure(figsize=(6, 5))
    for i in range(weights.shape[0]):
        plt.subplot(3, 4, i + 1)
        plt.imshow(weights[i, 0], cmap="viridis")
        plt.title(f"Filter {i}")
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task2_filters.png", dpi=150)
    plt.close()


# returns the first training image as a 28x28 numpy array (normalised like in training)
def first_train_image():
    tf = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train = torchvision.datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
    image, label = train[0]
    return image[0].numpy(), label


# applies each filter to the image with filter2D and plots filter / result pairs in a 5x4 grid
def plot_filter_results(weights, image):
    plt.figure(figsize=(6, 8))
    for i in range(weights.shape[0]):
        kernel = weights[i, 0].numpy()
        filtered = cv2.filter2D(image, -1, kernel)

        plt.subplot(5, 4, 2 * i + 1)
        plt.imshow(kernel, cmap="gray")
        plt.title(f"Filter {i}", fontsize=9)
        plt.xticks([])
        plt.yticks([])

        plt.subplot(5, 4, 2 * i + 2)
        plt.imshow(filtered, cmap="gray")
        plt.title(f"Result {i}", fontsize=9)
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task2_filter_results.png", dpi=150)
    plt.close()


# main function: prints the model, analyses conv1 and shows its effect on the first training image
def main(argv):
    model = load_model()
    print(model)

    with torch.no_grad():
        weights = model.conv1.weight
        print_filters(weights)
        plot_filters(weights)

        image, label = first_train_image()
        print(f"\nFirst training image label: {label}")
        plot_filter_results(weights, image)


if __name__ == "__main__":
    main(sys.argv)
