"""
train.py
--------
Training pipeline for the Smart Fruit Quality System.

Implements Transfer Learning using MobileNetV2 with:
- Data augmentation (rotation, flip, zoom)
- Pixel normalization ([-1, 1]) embedded inside the model
- Pre-trained ImageNet feature extractor (frozen base)
- Custom classification head with Dropout (0.2) and Softmax (4 classes)
- Early stopping, learning rate reduction, and model checkpointing
- Training history logging and loss/accuracy visualization plot
"""

import os
import sys
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script plotting
import matplotlib.pyplot as plt
import tensorflow as tf

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.preprocess import get_dataset_loaders, TARGET_SIZE, CLASS_NAMES

# Configuration
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "fruit_quality_model.keras")
PLOT_SAVE_PATH = os.path.join(MODEL_DIR, "training_history.png")

BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.001


def build_fruit_quality_model(num_classes=len(CLASS_NAMES)):
    """
    Builds the MobileNetV2 transfer learning model architecture.
    
    1. Input layer: (224, 224, 3)
    2. Data Augmentation: Horizontal flips, rotations, zooms (active only during training)
    3. Rescaling: Scales raw [0, 255] pixels to [-1.0, 1.0]
    4. Base Model: MobileNetV2 (ImageNet weights, frozen)
    5. GlobalAveragePooling2D: Flattens 2D feature maps to 1D vector (1280 features)
    6. Dropout: 20% rate to prevent co-adaptation/overfitting
    7. Dense Output: 4 units with Softmax activation
    """
    inputs = tf.keras.Input(shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3), name="input_image")

    # Data Augmentation layer
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.10)(x)
    x = tf.keras.layers.RandomZoom(0.10)(x)

    # Pixel Rescaling: MobileNetV2 expects values in [-1.0, 1.0]
    # (x / 127.5) - 1.0
    x = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="normalization")(x)

    # Base Pre-trained MobileNetV2
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3),
        include_top=False,
        weights="imagenet"
    )
    # Freeze the base model to preserve learned ImageNet features
    base_model.trainable = False

    x = base_model(x, training=False)

    # Classification Head
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout_regularization")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="quality_probabilities")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="SmartFruitQualityMobileNetV2")
    return model


def plot_and_save_history(history, save_path=PLOT_SAVE_PATH):
    """Generates and saves accuracy and loss learning curve graphs."""
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy", marker="o", color="#2563eb")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy", marker="s", color="#16a34a")
    plt.title("Model Accuracy Across Epochs", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim([0, 1.05])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss", marker="o", color="#dc2626")
    plt.plot(epochs_range, val_loss, label="Validation Loss", marker="s", color="#ea580c")
    plt.title("Model Loss Across Epochs", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Info] Training performance curve saved to: {save_path}")


def train(epochs=EPOCHS, batch_size=BATCH_SIZE):
    print("=" * 60)
    print(" SMART FRUIT QUALITY: MODEL TRAINING PIPELINE")
    print("=" * 60)

    # 1. Load Data
    print("\n[Step 1/5] Loading datasets...")
    train_ds, val_ds, test_ds, class_names = get_dataset_loaders(
        DATASET_DIR, batch_size=batch_size, target_size=TARGET_SIZE
    )
    print(f"Classes identified: {class_names}")

    # 2. Build Model
    print("\n[Step 2/5] Building MobileNetV2 Transfer Learning Architecture...")
    model = build_fruit_quality_model(num_classes=len(class_names))
    model.summary()

    # 3. Compile Model
    print("\n[Step 3/5] Compiling model...")
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    # 4. Configure Callbacks
    os.makedirs(MODEL_DIR, exist_ok=True)
    callbacks = [
        # Checkpoint: Saves ONLY the best model based on validation loss
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1
        ),
        # Early Stopping: Halts training if validation loss stops improving for 4 epochs
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce LR on Plateau: Halves the learning rate if validation loss plateaus
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    # 5. Execute Training
    print(f"\n[Step 4/5] Starting model training for up to {epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks
    )

    # 6. Save Learning Curve Visualization
    print("\n[Step 5/5] Generating training visualization plot...")
    plot_and_save_history(history, PLOT_SAVE_PATH)

    print("\n" + "=" * 60)
    print(" TRAINING COMPLETED SUCCESSFULLY!")
    print(f" Best model saved to: {MODEL_SAVE_PATH}")
    print("=" * 60)

    return model, history


if __name__ == "__main__":
    train()
