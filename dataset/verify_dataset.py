"""
verify_dataset.py
-----------------
Verifies the dataset structure, checks file counts, tests for corrupted images,
detects unsupported file formats, and evaluates class balance across train,
validation, and test partitions.
"""

import os
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

EXPECTED_CLASSES = ["fresh", "ripe", "overripe", "spoiled"]
EXPECTED_SPLITS = ["train", "validation", "test"]
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def verify():
    print("=" * 60)
    print(" SMART FRUIT QUALITY: DATASET VERIFICATION REPORT")
    print("=" * 60)
    
    overall_total = 0
    corrupt_count = 0
    unsupported_count = 0
    missing_classes = []
    
    split_counts = {split: {cls: 0 for cls in EXPECTED_CLASSES} for split in EXPECTED_SPLITS}
    class_totals = {cls: 0 for cls in EXPECTED_CLASSES}
    
    for split in EXPECTED_SPLITS:
        split_path = os.path.join(DATASET_DIR, split)
        if not os.path.exists(split_path):
            print(f"[!] Warning: Missing split directory: {split_path}")
            continue
            
        print(f"\n--- Checking '{split}' split ---")
        for cls in EXPECTED_CLASSES:
            cls_path = os.path.join(split_path, cls)
            if not os.path.exists(cls_path):
                print(f"  [MISSING] Class folder missing: {cls}")
                missing_classes.append(f"{split}/{cls}")
                continue
                
            files = [f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))]
            valid_images_in_class = 0
            
            for fname in files:
                fpath = os.path.join(cls_path, fname)
                ext = os.path.splitext(fname)[1].lower()
                
                # Check extension
                if ext not in ALLOWED_EXTENSIONS:
                    print(f"  [UNSUPPORTED] File format '{ext}': {fpath}")
                    unsupported_count += 1
                    continue
                
                # Check for image corruption
                try:
                    with Image.open(fpath) as img:
                        img.verify()
                    # Test actual load and convert
                    with Image.open(fpath) as img:
                        img.convert("RGB")
                    valid_images_in_class += 1
                except Exception as err:
                    print(f"  [CORRUPT] Image cannot be loaded: {fpath} ({err})")
                    corrupt_count += 1

            split_counts[split][cls] = valid_images_in_class
            class_totals[cls] += valid_images_in_class
            overall_total += valid_images_in_class
            print(f"  Class '{cls}': {valid_images_in_class} valid images")

    print("\n" + "=" * 60)
    print(" SUMMARY TABLE")
    print("=" * 60)
    print(f"{'Class':<12} | {'Train':<8} | {'Validation':<12} | {'Test':<8} | {'Total':<8}")
    print("-" * 60)
    for cls in EXPECTED_CLASSES:
        tr = split_counts["train"][cls]
        va = split_counts["validation"][cls]
        te = split_counts["test"][cls]
        tot = class_totals[cls]
        print(f"{cls:<12} | {tr:<8} | {va:<12} | {te:<8} | {tot:<8}")
    print("-" * 60)
    print(f"{'TOTAL':<12} | {sum(split_counts['train'].values()):<8} | {sum(split_counts['validation'].values()):<12} | {sum(split_counts['test'].values()):<8} | {overall_total:<8}")
    print("=" * 60)

    # Health Checks
    print("\nHEALTH CHECKS:")
    # 1. Missing classes
    if missing_classes:
        print(f"[FAIL] Missing classes detected: {missing_classes}")
    else:
        print("[PASS] All required classes are present in all splits.")

    # 2. Corrupt images
    if corrupt_count == 0:
        print("[PASS] 0 corrupt images found. All images decode cleanly.")
    else:
        print(f"[FAIL] {corrupt_count} corrupt images detected!")

    # 3. Unsupported files
    if unsupported_count == 0:
        print("[PASS] 0 unsupported file types found.")
    else:
        print(f"[FAIL] {unsupported_count} unsupported files detected!")

    # 4. Class balance check
    counts = list(class_totals.values())
    if len(counts) > 0 and max(counts) > 0:
        min_c, max_c = min(counts), max(counts)
        imbalance_ratio = min_c / max_c
        print(f"Class Balance Ratio (min/max): {imbalance_ratio:.2%}")
        if imbalance_ratio >= 0.80:
            print("[PASS] Classes are well balanced (ratio >= 80%).")
        else:
            print(f"[WARN] Class imbalance detected (min: {min_c}, max: {max_c}).")
            
    print("=" * 60)


if __name__ == "__main__":
    verify()
