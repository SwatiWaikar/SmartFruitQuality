"""
webcam_predict.py
-----------------
Webcam image acquisition and real-time classification module for the
Smart Fruit Quality System.

Features:
1. Live Interactive Video Feed:
   - Displays real-time camera feed with a target placement reticle.
   - Press [SPACEBAR] to capture frame and classify fruit.
   - Displays predicted condition and confidence directly on the live feed.
   - Press [q] or [ESC] to quit.
2. Single-Shot Snapshot Mode:
   - Captures a single frame, classifies it, and prints the result.
   - Useful for automated testing or headless environments.

Usage:
    python prediction/webcam_predict.py             (Live interactive mode)
    python prediction/webcam_predict.py --snapshot  (Single snapshot mode)
"""

import os
import sys
import time
import cv2

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from prediction.predict import predict_fruit_quality

DEFAULT_SAVE_PATH = os.path.join(PROJECT_ROOT, "static", "captured_fruit.jpg")


def get_camera(camera_index=0):
    """Initializes and returns an OpenCV VideoCapture object with DirectShow backend."""
    # cv2.CAP_DSHOW provides fast camera initialization on Windows
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        # Fallback to default backend
        cap = cv2.VideoCapture(camera_index)
    return cap


def capture_snapshot(camera_index=0, save_path=DEFAULT_SAVE_PATH):
    """
    Captures a single frame from the webcam, saves it to disk, and runs AI prediction.
    
    Args:
        camera_index (int): Camera device index (0 is default laptop webcam).
        save_path (str): Destination path for the captured JPEG.
        
    Returns:
        dict: Prediction results dictionary from predict_fruit_quality().
    """
    print(f"[Info] Opening webcam (device {camera_index})...")
    cap = get_camera(camera_index)
    
    if not cap.isOpened():
        return {
            "success": False,
            "error": f"Could not access webcam at index {camera_index}. Please check camera permissions."
        }

    # Warm up camera sensor by discarding the first few frames
    for _ in range(5):
        cap.read()
        time.sleep(0.05)

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return {
            "success": False,
            "error": "Failed to capture a valid frame from the camera."
        }

    # Ensure output directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, frame)
    print(f"[Info] Frame saved successfully to: {save_path}")

    # Run AI prediction
    print("[Info] Analyzing captured image with AI model...")
    result = predict_fruit_quality(save_path)
    return result


def run_live_webcam_stream(camera_index=0, save_path=DEFAULT_SAVE_PATH):
    """
    Launches an interactive OpenCV window with live camera feed and capture overlay.
    """
    print("=" * 60)
    print(" SMART FRUIT QUALITY: LIVE WEBCAM INTERFACE")
    print("=" * 60)
    print(" Instructions:")
    print("  - Place the fruit inside the green target reticle.")
    print("  - Press [SPACE] to capture and classify.")
    print("  - Press [q] or [ESC] to exit.")
    print("=" * 60)

    cap = get_camera(camera_index)
    if not cap.isOpened():
        print(f"[Error] Failed to open webcam at index {camera_index}.")
        print("Falling back to snapshot test...")
        return

    last_prediction_text = "Place fruit in box and press SPACE"
    last_confidence_text = ""
    status_color = (0, 255, 255)  # Yellow default

    window_name = "Smart Fruit Quality Detection (Press SPACE to Classify, q to Quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Warning] Missed video frame, continuing...")
            continue

        h, w, _ = frame.shape

        # Calculate central target box (224 x 224 area)
        box_size = 240
        x1 = max(0, (w - box_size) // 2)
        y1 = max(0, (h - box_size) // 2)
        x2 = min(w, x1 + box_size)
        y2 = min(h, y1 + box_size)

        # Draw green target placement box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame, "Align Fruit Here", (x1 + 10, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )

        # Top banner background
        cv2.rectangle(frame, (0, 0), (w, 65), (20, 20, 20), -1)

        # Display result text
        cv2.putText(
            frame, last_prediction_text, (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2
        )
        if last_confidence_text:
            cv2.putText(
                frame, last_confidence_text, (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1
            )

        # Bottom help banner
        cv2.putText(
            frame, "[SPACE]: Capture & Classify  |  [q]: Exit",
            (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
        )

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF

        # Exit on 'q' or ESC (ASCII 27)
        if key == ord("q") or key == 27:
            print("[Info] Exiting webcam interface.")
            break

        # Capture and Classify on SPACEBAR (ASCII 32)
        elif key == 32:
            print("\n[Info] Capturing frame for quality analysis...")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, frame)

            result = predict_fruit_quality(save_path)
            if result.get("success"):
                cls_name = result["predicted_class"].upper()
                conf = result["confidence_percentage"]
                last_prediction_text = f"Condition: {cls_name}"
                last_confidence_text = f"Model Confidence: {conf}"

                # Color-code banner: Green for fresh/ripe, Orange for overripe, Red for spoiled
                if cls_name in ["FRESH", "RIPE"]:
                    status_color = (0, 255, 0)      # Green
                elif cls_name == "OVERRIPE":
                    status_color = (0, 165, 255)    # Orange
                else:
                    status_color = (0, 0, 255)      # Red

                print(f"Result: {last_prediction_text} | {last_confidence_text}")
            else:
                last_prediction_text = "Analysis Error"
                last_confidence_text = result.get("error", "Unknown error")
                status_color = (0, 0, 255)

    cap.release()
    cv2.destroyAllWindows()


def main():
    if "--snapshot" in sys.argv:
        print("=" * 60)
        print(" SMART FRUIT QUALITY: SINGLE WEBCAM SNAPSHOT TEST")
        print("=" * 60)
        res = capture_snapshot(0, DEFAULT_SAVE_PATH)
        if res.get("success"):
            print("\n" + "-" * 40)
            print(f" PREDICTED CONDITION: {res['predicted_class'].upper()}")
            print(f" MODEL CONFIDENCE:    {res['confidence_percentage']}")
            print("-" * 40)
            print("Probabilities:")
            for c, p in res["probabilities"].items():
                print(f"  {c:<10}: {p*100:.1f}%")
        else:
            print(f"[Error] Snapshot failed: {res.get('error')}")
    else:
        run_live_webcam_stream()


if __name__ == "__main__":
    main()
