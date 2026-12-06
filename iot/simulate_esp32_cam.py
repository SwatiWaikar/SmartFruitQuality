"""
simulate_esp32_cam.py
---------------------
IoT Hardware Simulator for the Smart Fruit Quality System.

Simulates an ESP32-CAM microcontroller by sending a fruit image over an
HTTP POST multipart request to the Flask server's REST API endpoint (/api/predict).

This validates the complete IoT software pipeline before physical hardware arrives.

Usage:
    # 1. Ensure Flask is running in another terminal (python app.py)
    # 2. Run simulator:
    python iot/simulate_esp32_cam.py [optional/path/to/image.jpg]
"""

import os
import sys
import requests

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER_URL = "http://127.0.0.1:5000/api/predict"
DEFAULT_TEST_IMAGE = os.path.join(PROJECT_ROOT, "dataset", "test", "ripe", "ripe_001.jpg")


def simulate_esp32_transmission(image_path=DEFAULT_TEST_IMAGE, server_url=SERVER_URL):
    print("=" * 60)
    print(" SMART FRUIT QUALITY: ESP32-CAM SIMULATOR")
    print("=" * 60)

    if not os.path.isfile(image_path):
        print(f"[Error] Image not found: {image_path}")
        return False

    print(f"[ESP32-CAM] Reading captured JPEG buffer from: {image_path}")
    file_size_kb = os.path.getsize(image_path) / 1024
    print(f"[ESP32-CAM] Frame buffer size: {file_size_kb:.2f} KB")

    print(f"[ESP32-CAM] Connecting to server at: {server_url}...")
    try:
        with open(image_path, "rb") as img_file:
            files = {"image": (os.path.basename(image_path), img_file, "image/jpeg")}
            response = requests.post(server_url, files=files, timeout=10)

        print(f"[ESP32-CAM] HTTP Status Code: {response.status_code}")

        if response.status_code == 200:
            data = response.json()
            print("\n" + "-" * 40)
            print(" [ESP32-CAM] INCOMING INFERENCE RESULT")
            print("-" * 40)
            print(f" Predicted Condition: {data.get('predicted_class', '').upper()}")
            print(f" Model Confidence:    {data.get('confidence_percentage')}")
            print(f" Visible Defect:      {data.get('visible_defect')}")
            print("-" * 40)
            print(" Probabilities:")
            for cls_name, prob in data.get("probabilities", {}).items():
                print(f"   {cls_name:<10}: {prob * 100:.1f}%")
            print("=" * 60)
            print(" SUCCESS: Simulated IoT request completed successfully!")
            print("=" * 60)
            return True
        else:
            print(f"[Error] Server returned error: {response.text}")
            return False

    except requests.exceptions.ConnectionError:
        print("\n[Error] Could not connect to Flask server.")
        print("Please make sure 'app.py' is running in a terminal:")
        print("  .\\venv\\Scripts\\python.exe app.py")
        return False
    except Exception as err:
        print(f"[Error] Transmission failed: {err}")
        return False


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TEST_IMAGE
    simulate_esp32_transmission(target)
