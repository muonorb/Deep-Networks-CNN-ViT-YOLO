# Akashdeep Gangatkar Madhusudhan
# CS 5330 Project 5 - Extension: replace the first layer of the MNIST network with a fixed Gabor filter bank
# conv1 is set to 10 Gabor filters and frozen; the rest of the network is trained exactly as in Task 1

# import statements
import sys
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from task1_train import MyNetwork, get_loaders, evaluate, train_network, plot_curves

OUT_DIR = "output"
MODEL_PATH = "models/mnist_gabor.pth"


# returns n 5x5 Gabor kernels at evenly spaced angles (0 to 180 degrees), each zero-mean with unit norm
def gabor_bank(n=10, size=5):
    kernels = []
    for i in range(n):
        theta = i * np.pi / n
        k = cv2.getGaborKernel((size, size), sigma=1.5, theta=theta, lambd=4.0, gamma=0.5, psi=0)
        k = k - k.mean()
        kernels.append(k / np.linalg.norm(k))
    return np.array(kernels, dtype=np.float32)


# plots the Gabor filters next to the learned Task 1 filters
def plot_filter_comparison(gabor, learned):
    fig, axes = plt.subplots(2, 10, figsize=(12, 2.8))
    for i in range(10):
        for row, (w, name) in enumerate([(gabor, "Gabor"), (learned, "Learned")]):
            ax = axes[row, i]
            ax.imshow(w[i], cmap="viridis")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{i * 18}°", fontsize=9)
        axes[0, 0].set_ylabel("Gabor")
        axes[1, 0].set_ylabel("Learned")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/ext_gabor_filters.png", dpi=150)
    plt.close(fig)


# main function: builds the network with a frozen Gabor first layer, trains it and saves the results
def main(argv):
    epochs = int(argv[1]) if len(argv) > 1 else 5
    torch.manual_seed(42)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = get_loaders()
    model = MyNetwork()

    # set conv1 to the Gabor bank and freeze it
    gabor = gabor_bank()
    with torch.no_grad():
        model.conv1.weight.copy_(torch.from_numpy(gabor).unsqueeze(1))
        model.conv1.bias.zero_()
    model.conv1.weight.requires_grad = False
    model.conv1.bias.requires_grad = False
    model = model.to(device)

    # only the trainable layers are given to the optimizer
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01, momentum=0.5)

    seen, train_loss = [], []
    test_seen, test_loss, train_acc, test_acc = [0], [evaluate(model, test_loader, device)[0]], [], []
    for epoch in range(epochs):
        train_network(model, train_loader, optimizer, device, epoch, seen, train_loss)
        tr_loss, tr_acc = evaluate(model, train_loader, device)
        te_loss, te_acc = evaluate(model, test_loader, device)
        train_acc.append(tr_acc)
        test_acc.append(te_acc)
        test_seen.append((epoch + 1) * len(train_loader.dataset))
        test_loss.append(te_loss)
        print(f"Epoch {epoch + 1}: train loss {tr_loss:.4f} acc {tr_acc:.2f}% | "
              f"test loss {te_loss:.4f} acc {te_acc:.2f}%")

    plot_curves(seen, train_loss, test_seen, test_loss, train_acc, test_acc, prefix="ext_gabor")

    # the first layer should be unchanged after training
    assert torch.allclose(model.conv1.weight.cpu().squeeze(1), torch.from_numpy(gabor))
    learned = torch.load("models/mnist_cnn.pth", map_location="cpu")["conv1.weight"].squeeze(1).numpy()
    plot_filter_comparison(gabor, learned)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable}")
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main(sys.argv)
