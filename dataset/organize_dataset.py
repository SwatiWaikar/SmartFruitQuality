"""
organize_dataset.py
-------------------
Extracts, balances, and splits the Apple Quality dataset into:
- train/ (70%)
- validation/ (15%)
- test/ (15%)

Categories:
1. fresh
2. ripe
3. overripe
4. spoiled
"""

import os
import zipfile
import random
import requests
from io import BytesIO
from PIL import Image

# Set random seed for reproducibility
random.seed(42)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
DOWNLOADS_DIR = os.path.expanduser("~/Downloads")

ARCHIVE_6_PATH = os.path.join(DOWNLOADS_DIR, "archive (6).zip")
ARCHIVE_7_PATH = os.path.join(DOWNLOADS_DIR, "archive (7).zip")

# Target image count per class
TARGET_PER_CLASS = 120

# Splits: 70% Train (84), 15% Val (18), 15% Test (18)
SPLIT_TRAIN = 84
SPLIT_VAL = 18
SPLIT_TEST = 18

assert SPLIT_TRAIN + SPLIT_VAL + SPLIT_TEST == TARGET_PER_CLASS, "Splits must sum to target"

CLASSES = ["fresh", "ripe", "overripe", "spoiled"]
SPLITS = ["train", "validation", "test"]


def ensure_directories():
    """Ensure all train, validation, and test class folders exist."""
    for split in SPLITS:
        for cls in CLASSES:
            folder = os.path.join(DATASET_DIR, split, cls)
            os.makedirs(folder, exist_ok=True)


def is_valid_image(img_bytes):
    """Validate that image bytes can be decoded properly."""
    try:
        with Image.open(BytesIO(img_bytes)) as img:
            img.verify()
        # Re-open for format/mode check (verify invalidates the object)
        with Image.open(BytesIO(img_bytes)) as img:
            img.convert("RGB")
        return True
    except Exception:
        return False


def save_image(img_bytes, target_path):
    """Convert and save image bytes as clean JPEG."""
    with Image.open(BytesIO(img_bytes)) as img:
        rgb_img = img.convert("RGB")
        rgb_img.save(target_path, "JPEG", quality=95)


def collect_fresh(z7):
    """Collect valid fresh apple images from archive (7).zip."""
    print("Collecting 'fresh' apples from archive (7).zip...")
    fresh_names = [f for f in z7.namelist() if "apple" in f.lower() and "fresh" in f.lower() and not f.endswith("/")]
    random.shuffle(fresh_names)
    
    collected = []
    for name in fresh_names:
        data = z7.read(name)
        if is_valid_image(data):
            collected.append(data)
            if len(collected) >= TARGET_PER_CLASS:
                break
    print(f"Collected {len(collected)} 'fresh' images.")
    return collected


def collect_ripe(z6):
    """Collect valid ripe apple images from archive (6).zip."""
    print("Collecting 'ripe' apples from archive (6).zip...")
    ripe_names = [f for f in z6.namelist() if "apple" in f.lower() and "ripe" in f.lower() and "over" not in f.lower() and not f.endswith("/")]
    random.shuffle(ripe_names)
    
    collected = []
    for name in ripe_names:
        data = z6.read(name)
        if is_valid_image(data):
            collected.append(data)
            if len(collected) >= TARGET_PER_CLASS:
                break
    print(f"Collected {len(collected)} 'ripe' images.")
    return collected


def collect_overripe(z6):
    """Collect valid overripe apple images from archive (6).zip."""
    print("Collecting 'overripe' apples from archive (6).zip...")
    overripe_names = [f for f in z6.namelist() if "apple" in f.lower() and ("overripe" in f.lower() or "overipe" in f.lower()) and not f.endswith("/")]
    random.shuffle(overripe_names)
    
    collected = []
    for name in overripe_names:
        data = z6.read(name)
        if is_valid_image(data):
            collected.append(data)
            if len(collected) >= TARGET_PER_CLASS:
                break
    print(f"Collected {len(collected)} 'overripe' images.")
    return collected


def collect_spoiled(z7):
    """Collect spoiled (rotten) apples from archive (7).zip and open benchmark."""
    print("Collecting 'spoiled' apples...")
    rotten_names = [f for f in z7.namelist() if "apple" in f.lower() and "rotten" in f.lower() and not f.endswith("/")]
    collected = []
    
    for name in rotten_names:
        data = z7.read(name)
        if is_valid_image(data):
            collected.append(data)
    print(f"Collected {len(collected)} 'spoiled' images from archive (7).zip.")
    
    needed = TARGET_PER_CLASS - len(collected)
    if needed > 0:
        print(f"Fetching {needed} additional benchmark rotten apple images from open repository...")
        try:
            api_url = "https://api.github.com/repos/Bangkit-JKT2-D/fruits-fresh-rotten-classification/contents/Datasets/train/rottenapples"
            resp = requests.get(api_url, timeout=15)
            if resp.status_code == 200:
                files_list = resp.json()
                random.shuffle(files_list)
                for item in files_list:
                    if len(collected) >= TARGET_PER_CLASS:
                        break
                    download_url = item.get("download_url")
                    if download_url:
                        img_resp = requests.get(download_url, timeout=10)
                        if img_resp.status_code == 200 and is_valid_image(img_resp.content):
                            collected.append(img_resp.content)
            else:
                print(f"Notice: GitHub API returned status {resp.status_code}")
        except Exception as e:
            print(f"Notice: Could not fetch additional images: {e}")
            
    print(f"Total 'spoiled' images collected: {len(collected)}")
    return collected[:TARGET_PER_CLASS]


def distribute_and_save(images_by_class):
    """Distribute collected images into train, validation, and test folders."""
    print("\nSaving images into dataset directory structure...")
    for cls_name, img_list in images_by_class.items():
        total = len(img_list)
        train_end = min(SPLIT_TRAIN, total)
        val_end = min(train_end + SPLIT_VAL, total)
        
        train_imgs = img_list[:train_end]
        val_imgs = img_list[train_end:val_end]
        test_imgs = img_list[val_end:]
        
        splits_data = [
            ("train", train_imgs),
            ("validation", val_imgs),
            ("test", test_imgs),
        ]
        
        for split_name, imgs in splits_data:
            dest_dir = os.path.join(DATASET_DIR, split_name, cls_name)
            for idx, img_bytes in enumerate(imgs, 1):
                filename = f"{cls_name}_{idx:03d}.jpg"
                save_image(img_bytes, os.path.join(dest_dir, filename))
                
        print(f"  Class '{cls_name}': {len(train_imgs)} train, {len(val_imgs)} validation, {len(test_imgs)} test.")


def main():
    print("=" * 55)
    print(" SMART FRUIT QUALITY: DATASET ORGANIZER")
    print("=" * 55)
    
    if not os.path.exists(ARCHIVE_6_PATH) or not os.path.exists(ARCHIVE_7_PATH):
        print(f"Error: Missing zip archive(s) in {DOWNLOADS_DIR}")
        return

    ensure_directories()

    with zipfile.ZipFile(ARCHIVE_6_PATH, "r") as z6, zipfile.ZipFile(ARCHIVE_7_PATH, "r") as z7:
        fresh_imgs = collect_fresh(z7)
        ripe_imgs = collect_ripe(z6)
        overripe_imgs = collect_overripe(z6)
        spoiled_imgs = collect_spoiled(z7)
        
        images_by_class = {
            "fresh": fresh_imgs,
            "ripe": ripe_imgs,
            "overripe": overripe_imgs,
            "spoiled": spoiled_imgs
        }
        
        distribute_and_save(images_by_class)

    print("\nDataset organization completed successfully!")
    print("=" * 55)


if __name__ == "__main__":
    main()
