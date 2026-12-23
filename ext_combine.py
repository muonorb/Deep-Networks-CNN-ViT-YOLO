# Akashdeep Gangatkar Madhusudhan
# CS 5330 Project 5 - Extension: combine the stereo and pier Marine Situ data sets
# Builds a YOLO data set whose val/test sets are the pier split from Task 5 and whose train set is
# the pier train set plus the left images of the stereo data set (class names mapped to the pier classes)

# import statements
import os
import sys
import json
from collections import Counter

ROOT = "Dataset/MarineSitu"
PIER = f"{ROOT}/seattle-aquarium-pier/yolo_dataset"
STEREO = f"{ROOT}/mcrl-stereo-optiocal"
OUT = f"{ROOT}/combined_yolo"

PIER_NAMES = ["diver", "seal", "fish", "cage", "jellyfish", "bird", "object", "crustacea", "cephalopod", "rov"]
# stereo class -> pier class ("Fish School" boxes cover a whole group and are dropped)
CLASS_MAP = {"Crab": "crustacea", "Fish": "fish", "Seal": "seal"}


# links every file of src_dir into dst_dir
def link_all(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for f in os.listdir(src_dir):
        os.symlink(os.path.abspath(os.path.join(src_dir, f)), os.path.join(dst_dir, f))


# writes YOLO labels for the left stereo images into the train folders, returns the box counts per class
def add_stereo():
    coco = json.load(open(f"{STEREO}/output-stereo.json"))
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    boxes = {}
    for a in coco["annotations"]:
        boxes.setdefault(a["image_id"], []).append(a)

    counts = Counter()
    for img in coco["images"]:
        if img["stereo_side"] != "left":
            continue
        name = f"stereo_{img['id']}"
        os.symlink(os.path.abspath(f"{STEREO}/images/{img['file_name']}"), f"{OUT}/images/train/{name}.jpg")
        lines = []
        for a in boxes.get(img["id"], []):
            cls = CLASS_MAP.get(cat_name[a["category_id"]])
            if cls is None:
                continue
            x, y, w, h = a["bbox"]
            cx, cy = (x + w / 2) / img["width"], (y + h / 2) / img["height"]
            lines.append(f"{PIER_NAMES.index(cls)} {cx:.6f} {cy:.6f} {w / img['width']:.6f} {h / img['height']:.6f}")
            counts[cls] += 1
        with open(f"{OUT}/labels/train/{name}.txt", "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        counts["images"] += 1
    return counts


# writes the data.yaml for the combined data set
def write_yaml():
    names = "\n".join(f'  {i}: "{n}"' for i, n in enumerate(PIER_NAMES))
    with open(f"{OUT}/data.yaml", "w") as f:
        f.write(f'path: "{os.path.abspath(OUT)}"\ntrain: images/train\nval: images/val\ntest: images/test\n\n'
                f"nc: {len(PIER_NAMES)}\nnames:\n{names}\n")


# main function: builds the combined data set from the pier split and the stereo images
def main(argv):
    if os.path.exists(OUT):
        sys.exit(f"{OUT} already exists, delete it first")
    for split in ["train", "val", "test"]:
        for kind in ["images", "labels"]:
            link_all(f"{PIER}/{kind}/{split}", f"{OUT}/{kind}/{split}")
    counts = add_stereo()
    write_yaml()
    print(f"Added {counts.pop('images')} stereo images to train, boxes: {dict(counts)}")
    print(f"Train images: {len(os.listdir(f'{OUT}/images/train'))}")


if __name__ == "__main__":
    main(sys.argv)
