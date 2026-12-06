"""
preprocess.py
-------------
Image preprocessing module for the Smart Fruit Quality System.

Provides functions for:
1. Image validation (handling missing / corrupt files safely)
2. Image loading and RGB conversion
3. Image resizing (to standard 224x224 for MobileNetV2)
4. Normalization (scaling pixel values from [0, 255] to [-1, 1])
5. Data augmentation pipeline (rotation, flips, zoom for robust training)
6. TensorFlow dataset loaders for train, validation, and test partitions
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

# Target image dimensions for MobileNetV2
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
TARGET_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)
NUM_CHANNELS = 3

# Class names in alphabetical order (matches Keras image_dataset_from_directory)
CLASS_NAMES = ["fresh", "overripe", "ripe", "spoiled"]


def validate_image_file(image_path):
    """
    Checks if an image file exists, is non-empty, and can be decoded properly.
    
    Args:
        image_path (str): Full path to the image file.
        
    Returns:
        bool: True if the image is valid and readable, False otherwise.
    """
    if not isinstance(image_path, str) or not os.path.isfile(image_path):
        return False
    
    if os.path.getsize(image_path) == 0:
        return False

    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def load_and_preprocess_image(image_path, target_size=TARGET_SIZE):
    """
    Loads an image from disk, converts to RGB, resizes to target_size,
    and normalizes pixel intensities to the [-1.0, 1.0] range expected
    by MobileNetV2.
    
    Args:
        image_path (str): Path to the image file.
        target_size (tuple): (height, width) dimensions. Default (224, 224).
        
    Returns:
        np.ndarray: Preprocessed float32 image array with shape (224, 224, 3),
                    or None if the image is invalid.
    """
    if not validate_image_file(image_path):
        print(f"[Error] Cannot load invalid or corrupt image: {image_path}")
        return None

    # Load using OpenCV (reads in BGR order)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"[Error] OpenCV failed to decode image: {image_path}")
        return None

    # Convert BGR (OpenCV default) to RGB (Neural network standard)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Resize image to target dimensions (224x224)
    img_resized = cv2.resize(img_rgb, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)

    # Convert to float32
    img_float = img_resized.astype(np.float32)

    # Normalize from [0, 255] to [-1.0, 1.0] (MobileNetV2 standard)
    # Formula: (x / 127.5) - 1.0
    img_normalized = (img_float / 127.5) - 1.0

    return img_normalized


def prepare_for_inference(img_normalized):
    """
    Adds a batch dimension so a single image can be fed to a Keras model.
    Shape changes from (224, 224, 3) to (1, 224, 224, 3).
    
    Args:
        img_normalized (np.ndarray): Array of shape (224, 224, 3).
        
    Returns:
        np.ndarray: Array of shape (1, 224, 224, 3).
    """
    if img_normalized is None:
        return None
    return np.expand_dims(img_normalized, axis=0)


def load_image_for_model(image_path, target_size=TARGET_SIZE):
    """
    Loads an image from disk, converts to RGB, resizes to target_size,
    and returns a batch-ready float32 array in [0, 255] for model inference
    (the model contains internal [-1, 1] normalization layer).
    
    Args:
        image_path (str): Path to image file.
        target_size (tuple): (height, width).
        
    Returns:
        np.ndarray: Array of shape (1, 224, 224, 3) or None if invalid.
    """
    if not validate_image_file(image_path):
        return None
        
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None
        
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)
    img_float = img_resized.astype(np.float32)
    return np.expand_dims(img_float, axis=0)



def create_data_augmentation():
    """
    Builds a Keras Sequential layer pipeline for training-time data augmentation.
    Applies small random horizontal flips, rotations, and zooms to prevent overfitting.
    
    Returns:
        tf.keras.Sequential: Augmentation pipeline layer.
    """
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.10),     # Random rotation up to +/- 10% (~36 degrees)
        tf.keras.layers.RandomZoom(0.10),         # Random zoom up to +/- 10%
        tf.keras.layers.RandomContrast(0.10),     # Slight random brightness/contrast variance
    ], name="data_augmentation")
    
    return data_augmentation


def get_dataset_loaders(dataset_dir, batch_size=16, target_size=TARGET_SIZE):
    """
    Creates high-performance tf.data.Dataset loaders for train, validation, and test.
    Automatically labels images based on folder names.
    
    Args:
        dataset_dir (str): Base path containing train/, validation/, and test/ folders.
        batch_size (int): Number of images processed per step. Default 16.
        target_size (tuple): Target (height, width). Default (224, 224).
        
    Returns:
        tuple: (train_ds, val_ds, test_ds, class_names)
    """
    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "validation")
    test_dir = os.path.join(dataset_dir, "test")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=target_size,
        batch_size=batch_size,
        shuffle=True,
        seed=42
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=target_size,
        batch_size=batch_size,
        shuffle=False
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=target_size,
        batch_size=batch_size,
        shuffle=False
    )

    class_names = train_ds.class_names

    # Configure datasets for buffered prefetching to prevent GPU/CPU starvation
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


# -------------------------------------------------------------
# Module Self-Test Block
# -------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print(" SMART FRUIT QUALITY: PREPROCESSING MODULE TEST")
    print("=" * 60)

    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_img_path = os.path.join(base_path, "dataset", "train", "fresh", "fresh_001.jpg")

    print(f"\n1. Testing Image Validation on: {os.path.basename(test_img_path)}")
    is_valid = validate_image_file(test_img_path)
    print(f"   Image valid: {is_valid}")
    assert is_valid, "Test image should be valid!"

    print("\n2. Testing Load, RGB Conversion, Resize, and Normalization:")
    processed = load_and_preprocess_image(test_img_path)
    print(f"   Output shape: {processed.shape} (Expected: (224, 224, 3))")
    print(f"   Output dtype: {processed.dtype}")
    print(f"   Pixel min value: {processed.min():.4f} (Expected near -1.0)")
    print(f"   Pixel max value: {processed.max():.4f} (Expected near 1.0)")
    assert processed.shape == (224, 224, 3), "Shape mismatch!"
    assert -1.05 <= processed.min() <= 0.0, "Min value outside expected range!"
    assert 0.0 <= processed.max() <= 1.05, "Max value outside expected range!"

    print("\n3. Testing Preparation for Model Inference (Batch Dimension):")
    batch_img = prepare_for_inference(processed)
    print(f"   Batch shape: {batch_img.shape} (Expected: (1, 224, 224, 3))")
    assert batch_img.shape == (1, 224, 224, 3), "Batch shape mismatch!"

    print("\n4. Testing Safe Handling of Non-Existent / Invalid Image:")
    fake_img = load_and_preprocess_image("dataset/non_existent_image.jpg")
    print(f"   Result for invalid path: {fake_img} (Expected: None)")
    assert fake_img is None, "Invalid path should safely return None!"

    print("\n5. Testing Data Augmentation Pipeline:")
    augmentation_layer = create_data_augmentation()
    dummy_input = tf.random.uniform((1, 224, 224, 3), minval=-1.0, maxval=1.0)
    augmented_output = augmentation_layer(dummy_input, training=True)
    print(f"   Augmented output shape: {augmented_output.shape}")
    assert augmented_output.shape == (1, 224, 224, 3), "Augmentation shape mismatch!"

    print("\n6. Testing TensorFlow Dataset Loaders:")
    dataset_dir = os.path.join(base_path, "dataset")
    train_ds, val_ds, test_ds, classes = get_dataset_loaders(dataset_dir, batch_size=16)
    print(f"   Detected classes: {classes}")
    assert classes == ["fresh", "overripe", "ripe", "spoiled"], f"Unexpected classes: {classes}"

    # Fetch a sample batch from train dataset
    for images, labels in train_ds.take(1):
        print(f"   Sample batch images shape: {images.shape}")
        print(f"   Sample batch labels shape: {labels.shape}")
        print(f"   Sample batch labels: {labels.numpy()[:6]}")

    print("\n" + "=" * 60)
    print(" ALL PREPROCESSING TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
