# Akashdeep Gangatkar Madhusudhan
# CS 5330 Project 5 - Task 1: build, train and save a CNN for MNIST digit recognition

# import statements
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt

DATA_DIR = "Dataset"
MODEL_PATH = "models/mnist_cnn.pth"
OUT_DIR = "output"


# class definitions
class MyNetwork(nn.Module):
    # sets up the layers of the network
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)   # 10 5x5 filters
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)  # 20 5x5 filters
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(320, 50)                  # 20 channels * 4 * 4 after the second pool
        self.fc2 = nn.Linear(50, 10)

    # computes a forward pass for the network
    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))                 # 28 -> 24 -> 12
        x = F.relu(F.max_pool2d(self.dropout(self.conv2(x)), 2))   # 12 -> 8 -> 4
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return F.log_softmax(self.fc2(x), dim=1)


# returns the MNIST train and test loaders (test set is not shuffled)
def get_loaders(batch_size=64):
    tf = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train = torchvision.datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
    test = torchvision.datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test, batch_size=1000, shuffle=False)
    return train_loader, test_loader


# plots the first six digits of the test set in a 2x3 grid
def plot_first_six(test_loader):
    images, labels = next(iter(test_loader))
    plt.figure(figsize=(6, 4))
    for i in range(6):
        plt.subplot(2, 3, i + 1)
        plt.imshow(images[i][0], cmap="gray")
        plt.title(f"Label: {labels[i].item()}")
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/task1_first_six.png", dpi=150)
    plt.close()


# returns the average loss and accuracy (%) of the model on a data loader
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += F.nll_loss(output, target, reduction="sum").item()
            correct += (output.argmax(dim=1) == target).sum().item()
    n = len(loader.dataset)
    return total_loss / n, 100.0 * correct / n


# trains the model for one epoch, recording the batch loss every 50 batches
def train_network(model, loader, optimizer, device, epoch, seen_log, loss_log):
    model.train()
    n = len(loader.dataset)
    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = F.nll_loss(model(data), target)
        loss.backward()
        optimizer.step()
        if batch_idx % 50 == 0:
            seen_log.append(epoch * n + batch_idx * len(data))
            loss_log.append(loss.item())


# saves the loss plot and the accuracy plot
def plot_curves(seen, train_loss, test_seen, test_loss, train_acc, test_acc, prefix="task1"):
    plt.figure(figsize=(7, 4))
    plt.plot(seen, train_loss, color="tab:blue", label="Train loss")
    plt.scatter(test_seen, test_loss, color="tab:red", zorder=3, label="Test loss")
    plt.xlabel("Number of training examples seen")
    plt.ylabel("Negative log likelihood loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{prefix}_loss.png", dpi=150)
    plt.close()

    epochs = range(1, len(train_acc) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, train_acc, "o-", color="tab:blue", label="Train accuracy")
    plt.plot(epochs, test_acc, "s-", color="tab:green", label="Test accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.xticks(list(epochs))
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{prefix}_accuracy.png", dpi=150)
    plt.close()


# main function: loads data, trains for 5 epochs, plots results and saves the model
def main(argv):
    epochs = int(argv[1]) if len(argv) > 1 else 5
    torch.manual_seed(42)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = get_loaders()
    plot_first_six(test_loader)

    model = MyNetwork().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

    seen, train_loss = [], []
    test_seen, test_loss, train_acc, test_acc = [], [], [], []

    # test loss before any training, as in the tutorial plot
    test_seen.append(0)
    test_loss.append(evaluate(model, test_loader, device)[0])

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

    plot_curves(seen, train_loss, test_seen, test_loss, train_acc, test_acc)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main(sys.argv)
