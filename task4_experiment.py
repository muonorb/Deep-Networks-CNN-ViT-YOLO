# Akashdeep Gangatkar Madhusudhan
# CS 5330 Project 5 - Task 4: automated experiment on the CNN using the KMNIST data set
# Varies the number of filters, the dropout rate and the hidden nodes one at a time (round-robin)

# import statements
import sys
import csv
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt

DATA_DIR = "Dataset"
OUT_DIR = "output"
EPOCHS = 5
TRAIN_SIZE = 10000
VAL_SIZE = 5000

# values tried along each dimension, and the starting (baseline) settings
SEARCH_SPACE = {
    "filters": [2, 4, 6, 8, 10, 16, 24, 32, 48, 64],
    "dropout": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "hidden": [10, 20, 30, 50, 75, 100, 150, 200, 300, 500],
}
BASELINE = {"filters": 10, "dropout": 0.5, "hidden": 50}


# class definitions
class ExpNetwork(nn.Module):
    # same layout as the Task 1 CNN, with the filters, dropout and hidden nodes as parameters
    def __init__(self, filters, dropout, hidden):
        super().__init__()
        self.conv1 = nn.Conv2d(1, filters, kernel_size=5)
        self.conv2 = nn.Conv2d(filters, 2 * filters, kernel_size=5)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(2 * filters * 4 * 4, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    # computes a forward pass for the network
    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.dropout(self.conv2(x)), 2))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return F.log_softmax(self.fc2(x), dim=1)


# loads KMNIST and returns normalised train / validation / test tensors on the device
def load_data(device):
    train = torchvision.datasets.KMNIST(DATA_DIR, train=True, download=True)
    test = torchvision.datasets.KMNIST(DATA_DIR, train=False, download=True)

    # fixed random split of the 60k training images into a 10k train subset and a 5k validation set
    perm = torch.randperm(len(train.data), generator=torch.Generator().manual_seed(0))
    train_idx, val_idx = perm[:TRAIN_SIZE], perm[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE]

    x_all = train.data.float().unsqueeze(1) / 255.0
    mean, std = x_all[train_idx].mean(), x_all[train_idx].std()

    def prep(x, y):
        return ((x - mean) / std).to(device), y.to(device)

    x_test = test.data.float().unsqueeze(1) / 255.0
    return (prep(x_all[train_idx], train.targets[train_idx]),
            prep(x_all[val_idx], train.targets[val_idx]),
            prep(x_test, test.targets))


# returns the accuracy (%) of the model on a set of images
def accuracy(model, data):
    x, y = data
    model.eval()
    with torch.no_grad():
        correct = sum((model(x[i:i + 2000]).argmax(1) == y[i:i + 2000]).sum().item()
                      for i in range(0, len(y), 2000))
    return 100.0 * correct / len(y)


# trains one network with the given settings and returns its scores and training time
def run_experiment(settings, data, device, batch_size=64):
    (x_tr, y_tr), val, test = data
    torch.manual_seed(1)
    model = ExpNetwork(**settings).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

    start = time.time()
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(y_tr), device=device)
        for i in range(0, len(y_tr), batch_size):
            idx = order[i:i + batch_size]
            optimizer.zero_grad()
            F.nll_loss(model(x_tr[idx]), y_tr[idx]).backward()
            optimizer.step()
    if device == "mps":
        torch.mps.synchronize()
    train_time = time.time() - start

    return {
        "train_acc": accuracy(model, (x_tr, y_tr)),
        "val_acc": accuracy(model, val),
        "test_acc": accuracy(model, test),
        "time": train_time,
        "params": sum(p.numel() for p in model.parameters()),
    }


# round-robin linear search: sweeps one dimension at a time, keeping the best value (by validation accuracy)
def linear_search(data, device, rounds=2):
    best = dict(BASELINE)
    results = []
    for rnd in range(1, rounds + 1):
        for dim, values in SEARCH_SPACE.items():
            sweep = []
            for v in values:
                settings = dict(best, **{dim: v})
                scores = run_experiment(settings, data, device)
                row = {"round": rnd, "dimension": dim, **settings, **scores}
                results.append(row)
                sweep.append(row)
                print(f"R{rnd} {dim:7s}={v:<5} filters={settings['filters']:<3} dropout={settings['dropout']:<4} "
                      f"hidden={settings['hidden']:<4} | train {scores['train_acc']:6.2f} val {scores['val_acc']:6.2f} "
                      f"test {scores['test_acc']:6.2f} | {scores['time']:5.1f}s", flush=True)
            best[dim] = max(sweep, key=lambda r: r["val_acc"])[dim]
            print(f"--> best {dim} = {best[dim]}  (current best settings: {best})", flush=True)
    return results, best


# saves all results to a csv file
def save_csv(results, path=f"{OUT_DIR}/task4_results.csv"):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


# plots accuracy (left axis) and training time (right axis) against each dimension, one line per round
def plot_results(results):
    labels = {"filters": "Number of conv1 filters (conv2 = 2x)", "dropout": "Dropout rate",
              "hidden": "Hidden nodes in the dense layer"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (dim, values) in zip(axes, SEARCH_SPACE.items()):
        tax = ax.twinx()
        xs = range(len(values))   # evenly spaced positions, labelled with the actual values
        for rnd, style in [(1, "--"), (2, "-")]:
            rows = [r for r in results if r["dimension"] == dim and r["round"] == rnd]
            ax.plot(xs, [r["train_acc"] for r in rows], style, marker="o", ms=3, color="tab:blue",
                    label=f"Train (round {rnd})")
            ax.plot(xs, [r["test_acc"] for r in rows], style, marker="s", ms=3, color="tab:green",
                    label=f"Test (round {rnd})")
            tax.plot(xs, [r["time"] for r in rows], style, color="tab:red", alpha=0.5,
                     label=f"Time (round {rnd})")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([str(v) for v in values])
        ax.set_xlabel(labels[dim])
        ax.set_ylabel("Accuracy (%)")
        tax.set_ylim(0, 4.5)
        tax.set_ylabel("Training time (s)", color="tab:red")
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = fig.axes[3].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=6, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{OUT_DIR}/task4_results.png", dpi=150)
    plt.close(fig)


# main function: runs the round-robin search, saves the results table and the plots
def main(argv):
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    data = load_data(device)
    results, best = linear_search(data, device)
    save_csv(results)
    plot_results(results)
    print(f"Best settings: {best}")


if __name__ == "__main__":
    main(sys.argv)
