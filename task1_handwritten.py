# Akashdeep Gangatkar Madhusudhan
# CS 5330 Project 5 - Task 1: run the trained network on my own handwritten digits

# import statements
import sys
import os
import cv2
import torch
import matplotlib.pyplot as plt
from task1_test import load_model
from task1_train import OUT_DIR

IMAGE_DIR = "handwritten"


# reads a cropped digit image and converts it to a normalised 1x28x28 tensor like MNIST
def preprocess(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
    img = 255 - img                                   # black ink on white paper -> white on black
    tensor = torch.tensor(img, dtype=torch.float32) / 255.0
    tensor = (tensor - 0.1307) / 0.3081               # same normalisation as training
    return tensor.unsqueeze(0)


# plots the original photos (top row) above the processed 28x28 inputs (bottom row)
def plot_original_vs_processed(originals, images, labels):
    n = len(images)
    plt.figure(figsize=(1.6 * n, 3.6))
    for i in range(n):
        plt.subplot(2, n, i + 1)
        plt.imshow(originals[i], cmap="gray")
        plt.title(f"Original {labels[i]}")
        plt.xticks([])
        plt.yticks([])
        plt.subplot(2, n, n + i + 1)
        plt.imshow(images[i][0], cmap="gray")
        plt.title("28x28 input")
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task1_handwritten_processing.png", dpi=150)
    plt.close()


# plots every processed digit with its prediction and true label (label taken from the file name)
def plot_results(images, preds, labels):
    plt.figure(figsize=(10, 4.5))
    for i in range(len(images)):
        plt.subplot(2, 5, i + 1)
        plt.imshow(images[i][0], cmap="gray")
        plt.title(f"Pred: {preds[i]}  (true: {labels[i]})")
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task1_handwritten.png", dpi=150)
    plt.close()


# main function: classifies every image in the handwritten folder (files named 0.png ... 9.png)
def main(argv):
    folder = argv[1] if len(argv) > 1 else IMAGE_DIR
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))

    model = load_model()
    images = torch.stack([preprocess(os.path.join(folder, f)) for f in files])
    labels = [os.path.splitext(f)[0] for f in files]

    with torch.no_grad():
        preds = model(images).argmax(dim=1).tolist()

    correct = 0
    for f, p, l in zip(files, preds, labels):
        print(f"{f}: predicted {p}, true {l}")
        correct += str(p) == l
    print(f"Correct: {correct}/{len(files)}")

    originals = [cv2.imread(os.path.join(folder, f), cv2.IMREAD_GRAYSCALE) for f in files]
    plot_original_vs_processed(originals, images, labels)
    plot_results(images, preds, labels)


if __name__ == "__main__":
    main(sys.argv)
