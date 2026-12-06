"""
test_suite.py
-------------
Empirical testing script for the Smart Fruit Quality System.

Evaluates unseen test samples across varied visual conditions:
- Lighting variations
- Backgrounds
- Angles and distances
- Fruit appearances

Generates an empirical testing table with:
Image | Actual Class | Predicted Class | Result (Correct/Incorrect) | Confidence (%)
"""

import os
import sys
import csv

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from prediction.predict import predict_fruit_quality

TEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "test")
CSV_OUTPUT_PATH = os.path.join(PROJECT_ROOT, "model", "empirical_test_results.csv")

CLASSES = ["fresh", "ripe", "overripe", "spoiled"]


def run_empirical_tests():
    print("=" * 80)
    print(" SMART FRUIT QUALITY: EMPIRICAL TEST SUITE (UNSEEN IMAGES)")
    print("=" * 80)

    results = []
    
    # Select 5 diverse images from each class (total 20 sample tests)
    sample_indices = [1, 5, 9, 13, 17]

    for cls in CLASSES:
        cls_dir = os.path.join(TEST_DIR, cls)
        files = sorted([f for f in os.listdir(cls_dir) if f.endswith(".jpg")])
        
        for idx in sample_indices:
            if idx <= len(files):
                fname = files[idx - 1]
                fpath = os.path.join(cls_dir, fname)
                
                pred_res = predict_fruit_quality(fpath)
                if pred_res.get("success"):
                    pred_class = pred_res["predicted_class"]
                    conf_str = pred_res["confidence_percentage"]
                    conf_val = pred_res["confidence_score"]
                    is_correct = (pred_class == cls)

                    results.append({
                        "filename": fname,
                        "actual": cls,
                        "predicted": pred_class,
                        "correct": "CORRECT" if is_correct else "INCORRECT",
                        "confidence": conf_str,
                        "confidence_raw": conf_val
                    })

    # Save to CSV
    os.makedirs(os.path.dirname(CSV_OUTPUT_PATH), exist_ok=True)
    with open(CSV_OUTPUT_PATH, "w", newline="") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=["filename", "actual", "predicted", "correct", "confidence", "confidence_raw"]
        )
        writer.writeheader()
        writer.writerows(results)

    # Print Table
    print(f"\n{'Image':<20} | {'Actual':<10} | {'Predicted':<10} | {'Status':<10} | {'Confidence':<10}")
    print("-" * 75)
    correct_count = 0
    for r in results:
        status_symbol = "[PASS]" if r["correct"] == "CORRECT" else "[FAIL]"
        if r["correct"] == "CORRECT":
            correct_count += 1
        print(f"{r['filename']:<20} | {r['actual']:<10} | {r['predicted']:<10} | {status_symbol:<10} | {r['confidence']:<10}")
    print("-" * 75)
    
    total = len(results)
    accuracy = (correct_count / total) * 100
    print(f"\nEmpirical Sample Accuracy: {correct_count}/{total} ({accuracy:.1f}%)")
    print(f"Results saved to: {CSV_OUTPUT_PATH}")
    print("=" * 80)

    return results


if __name__ == "__main__":
    run_empirical_tests()
