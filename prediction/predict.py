"""
predict.py
----------
Single-image prediction module and CLI script for the Smart Fruit Quality System.

Usage:
    python prediction/predict.py path/to/fruit_image.jpg
"""

import os
import sys
import numpy as np
import tensorflow as tf

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.preprocess import (
    load_image_for_model,
    validate_image_file,
    CLASS_NAMES,
)

DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "fruit_quality_model.keras")

# Global cached model instance to prevent reloading weights repeatedly
_CACHED_MODEL = None


def get_model(model_path=DEFAULT_MODEL_PATH):
    """Loads and caches the trained Keras model."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Model file not found at: {model_path}\nPlease train the model first by running model/train.py"
            )
        _CACHED_MODEL = tf.keras.models.load_model(model_path)
    return _CACHED_MODEL


def predict_fruit_quality(image_path, model_path=DEFAULT_MODEL_PATH):
    """
    Analyzes an input fruit image and returns predicted condition and confidence scores.
    
    Args:
        image_path (str): Path to the image file to evaluate.
        model_path (str, optional): Path to .keras model file.
        
    Returns:
        dict: Prediction results including:
            - 'success': bool
            - 'predicted_class': str (fresh, overripe, ripe, spoiled)
            - 'confidence_score': float (0.0 to 1.0)
            - 'confidence_percentage': str (e.g. '95.4%')
            - 'probabilities': dict mapping each class name to its probability float
            - 'error': str (if failed)
    """
    if not validate_image_file(image_path):
        return {
            "success": False,
            "error": f"Image file is missing, empty, or unreadable: {image_path}"
        }

    try:
        model = get_model(model_path)
    except Exception as err:
        return {
            "success": False,
            "error": f"Failed to load model: {err}"
        }

    # Preprocess image into batch tensor (1, 224, 224, 3)
    img_tensor = load_image_for_model(image_path)
    if img_tensor is None:
        return {
            "success": False,
            "error": f"Failed to decode or preprocess image: {image_path}"
        }

    # Run inference
    preds = model.predict(img_tensor, verbose=0)[0]
    predicted_idx = int(np.argmax(preds))
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence = float(preds[predicted_idx])

    probabilities = {
        cls_name: round(float(prob), 4)
        for cls_name, prob in zip(CLASS_NAMES, preds)
    }

    return {
        "success": True,
        "image_path": image_path,
        "predicted_class": predicted_class,
        "confidence_score": confidence,
        "confidence_percentage": f"{confidence * 100:.1f}%",
        "probabilities": probabilities
    }


def main():
    print("=" * 60)
    print(" SMART FRUIT QUALITY: SINGLE IMAGE PREDICTION")
    print("=" * 60)

    # Determine target image
    if len(sys.argv) > 1:
        target_path = sys.argv[1]
    else:
        # Default fallback to an example test image
        default_test = os.path.join(PROJECT_ROOT, "dataset", "test", "ripe", "ripe_001.jpg")
        print("[Notice] No image path provided in command arguments.")
        print(f"[Notice] Using default sample test image: {default_test}")
        print("Usage hint: python prediction/predict.py <path/to/image.jpg>\n")
        target_path = default_test

    if not os.path.isfile(target_path):
        print(f"[Error] Specified image does not exist: {target_path}")
        sys.exit(1)

    print(f"Analyzing Image: {os.path.abspath(target_path)}")
    result = predict_fruit_quality(target_path)

    if not result.get("success"):
        print(f"[Error] Prediction failed: {result.get('error')}")
        sys.exit(1)

    pred_class = result["predicted_class"].upper()
    confidence = result["confidence_percentage"]

    print("\n" + "-" * 40)
    print(f" PREDICTED CONDITION: {pred_class}")
    print(f" MODEL CONFIDENCE:    {confidence}")
    print("-" * 40)

    print("\nClass Probability Breakdown:")
    for cls_name, prob in result["probabilities"].items():
        bar_len = int(prob * 30)
        bar = "#" * bar_len + "-" * (30 - bar_len)
        print(f"  {cls_name:<10}: {prob * 100:>5.1f}%  [{bar}]")

    print("\n" + "=" * 60)
    print(" ACADEMIC DISCLAIMER:")
    print(" This prediction reflects optical visual characteristics")
    print(" analyzed by a MobileNetV2 computer vision model.")
    print(" It does NOT guarantee biochemical or clinical food safety.")
    print("=" * 60)


if __name__ == "__main__":
    main()
