# Recognition with Deep Networks: CNNs, Vision Transformers and YOLO

A set of deep-learning experiments in PyTorch, from digit recognition to underwater object detection:

- a **CNN** trained on MNIST (98.6% test accuracy) and tested on real handwritten digits;
- an analysis of what the **first convolutional layer learns**, and a version where that layer is
  replaced by a fixed **Gabor filter bank**;
- a **Vision Transformer** trained on MNIST and compared with the CNN;
- an automated **hyperparameter search** (filters, dropout, hidden nodes) on Kuzushiji-MNIST;
- a **YOLO26n** detector trained on underwater footage from a private marine data set, and improved by
  combining two camera data sets.

## Results

| Experiment | Result |
|---|---|
| CNN on MNIST (5 epochs, 21,840 parameters) | **98.64%** test accuracy |
| CNN on 10 handwritten digits | **10/10** correct |
| Second handwritten set (thin pen, uneven light) | 5/10; **9/10** with threshold + dilation + centering (preprocessing study in the report) |
| Vision Transformer on MNIST (15 epochs, 104,842 parameters) | 98.76% best, 98.39% final |
| CNN with a fixed Gabor first layer | 98.58% best (vs 98.64% learned) |
| KMNIST hyperparameter search (60 runs) | test accuracy 70.09% → **82.31%** |
| YOLO26n, pier data set (test) | mAP50 0.807, mAP50-95 0.539 (weighted by instances) |
| YOLO26n, pier + stereo data (test) | mAP50 **0.846**, mAP50-95 **0.602** |

> The YOLO models were trained on **MarineSitu**, a confidential industry data set of underwater
> camera footage (divers, seals, fish, jellyfish, birds and more) shared under confidentiality. The
> data and trained weights are not included in this repository; the pipeline code, training metrics,
> plots and analysis are.

**Handwritten digits**

![Handwritten predictions](output/task1_handwritten.png)

**First-layer filters and their effect on a digit**

<img src="output/task2_filter_results.png" width="450" alt="First-layer filters">

**KMNIST hyperparameter search** (training accuracy in blue, test accuracy in green, training time in
red)

![KMNIST experiment](output/task4_results.png)

**YOLO training curves (pier data set)**

![YOLO results](output/task5_results.png)

The full analysis is in [CS_5330_Project_5_Report.pdf](CS_5330_Project_5_Report.pdf).

## Highlights

- **Data matters as much as the model.** The CNN reaches almost 99% on MNIST but drops to 5/10 on
  digits written with a thin pen under uneven light; matching the MNIST preprocessing (threshold,
  dilation, centering) brings it back to 9/10.
- **CNN vs Transformer.** The transformer reaches a similar accuracy with five times more parameters
  and about twenty times the training time, because it has to learn locality that a CNN has built in.
- **Learned filters are edge detectors.** Replacing the first layer with fixed Gabor filters gives
  nearly the same accuracy, and even learns faster in the first epoch.
- **Hyperparameters.** The number of filters had the biggest effect on KMNIST (64% with 2 filters,
  83% with 48); dropout and hidden-layer size mattered much less.
- **More data for YOLO.** Adding 1,186 stereo-camera images to training raised mean test mAP50 from
  0.445 to 0.492 across classes, with the largest gains for seals and birds.

## Requirements

- Python 3.14 (tested on macOS with an Apple M3 Pro)
- PyTorch with the MPS backend on Apple Silicon; the scripts fall back to CUDA or the CPU

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Run every script from the repository root. Figures and CSVs are written to `output/` and trained
networks to `models/`. The later scripts use the model that `task1_train.py` saves (the trained models
are already included in `models/`).

```bash
# CNN on MNIST
python task1_train.py                       # train, plot, save models/mnist_cnn.pth
python task1_test.py                        # predictions on the first 10 test images
python task1_handwritten.py                 # handwritten digits in handwritten/
python task1_handwritten.py handwritten/set2   # second handwritten set (5/10 with the default preprocessing)

# First-layer analysis
python task2_examine.py

# Vision Transformer
python task3_transformer.py

# KMNIST hyperparameter search
python task4_experiment.py

# Gabor first layer (run after task1_train.py)
python ext_gabor.py
```

### YOLO object detection

> **The underwater data set is not included.** It is a private data set shared under confidentiality,
> so the commands below only run if you have access to it and place it under `Dataset/MarineSitu/`
> in the layout shown in [Dataset](#dataset). The training metrics and plots from both runs are in
> `runs/`.

```bash
# 1. Build the train/val/test split for the pier data set
python yoloTaskCode/coco2yolo-v2.py Dataset/MarineSitu/seattle-aquarium-pier/output.json --method coverage --divisions 6 --seed 15

# 2. Train YOLO26n
python yoloTaskCode/train_yolo.py Dataset/MarineSitu/seattle-aquarium-pier/yolo_dataset/data.yaml --model yolo26n.pt --imgsz 960 --epochs 20 --batch 8

# 3. Add the stereo data set to training (val/test unchanged) and train again
python ext_combine.py
python yoloTaskCode/train_yolo.py Dataset/MarineSitu/combined_yolo/data.yaml --model yolo26n.pt --imgsz 960 --epochs 20 --batch 8
```

`yoloTaskCode/category_statistics.py` prints the number of boxes per class.

Training settings: the nano model, because a larger one would mostly overfit on about 2,000 images;
image size 960 to keep small fish visible; 20 epochs so that mosaic augmentation (first 10 epochs) is
actually used. Training took about an hour on an M3 Pro.

## Dataset

**MNIST and KMNIST are not included.** They are downloaded automatically by torchvision into
`Dataset/MNIST/` and `Dataset/KMNIST/` the first time a script that needs them runs (about 140 MB,
needs an internet connection). To download them ahead of time:

```bash
python -c "import torchvision as tv; tv.datasets.MNIST('Dataset', download=True); tv.datasets.KMNIST('Dataset', download=True)"
```

**The MarineSitu underwater data set is not included.** It is private data shared under
confidentiality and cannot be redistributed. With access to it, the YOLO scripts expect this layout:

```
Dataset/
├── MNIST/                                  downloaded on first run
├── KMNIST/                                 downloaded on first run
└── MarineSitu/                             private, not included
    ├── seattle-aquarium-pier/
    │   ├── output.json                     COCO annotations
    │   └── images/
    └── mcrl-stereo-optiocal/
        ├── output-stereo.json              COCO annotations
        └── images/
```

The YOLO splits (`yolo_dataset/`, `combined_yolo/`) are generated from it by the commands above.

## Project structure

```
.
├── task1_train.py          # CNN definition, training and plots
├── task1_test.py           # predictions on MNIST test images
├── task1_handwritten.py    # predictions on handwritten digits
├── task2_examine.py        # first-layer filters and their responses
├── task3_transformer.py    # Vision Transformer on MNIST
├── task4_experiment.py     # KMNIST hyperparameter search
├── ext_gabor.py            # CNN with a fixed Gabor first layer
├── ext_combine.py          # merges the stereo and pier data sets for YOLO
├── NetTransformer-template.py
├── yoloTaskCode/           # COCO → YOLO conversion, class statistics, YOLO training
├── handwritten/            # handwritten digits (0.png ... 9.png) and a second set in set2/
├── Dataset/                # MNIST and KMNIST download here on first run
├── models/                 # trained CNN, Gabor CNN and transformer
├── runs/                   # YOLO training metrics and plots
├── yolo26n.pt              # pretrained YOLO26n weights
├── output/                 # figures and CSVs
├── report.tex
└── CS_5330_Project_5_Report.pdf
```

## Author

Akashdeep Gangatkar Madhusudhan

## Acknowledgements

Built as part of CS 5330 Computer Vision at Northeastern University, working with
**Prof. Bruce A. Maxwell**, who provided the following (his name is kept in the file headers):

- `NetTransformer-template.py`: the Vision Transformer template (with Andy Zhao), completed in
  `task3_transformer.py`
- `yoloTaskCode/coco2yolo-v2.py`, `yoloTaskCode/category_statistics.py`, `yoloTaskCode/train_yolo.py`:
  data conversion and YOLO training scripts
- Access to the private MarineSitu underwater data sets (not included in this repository)

Other data and models: [MNIST](http://yann.lecun.com/exdb/mnist/),
[Kuzushiji-MNIST](https://github.com/rois-codh/kmnist) (CC BY-SA 4.0) and
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
