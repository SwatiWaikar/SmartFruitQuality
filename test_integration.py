"""
test_integration.py
-------------------
End-to-end system integration test script for the Smart Fruit Quality System.

Verifies that all interconnected modules work seamlessly together:
1. Preprocessing module
2. AI Model loading & inference
3. CLI prediction pipeline
4. Flask Web Application routes
5. IoT API endpoint & payload handling
"""

import os
import sys
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def run_integration_tests():
    print("=" * 65)
    print(" SMART FRUIT QUALITY: FULL SYSTEM INTEGRATION TEST")
    print("=" * 65)

    test_image_path = os.path.join(PROJECT_ROOT, "dataset", "test", "ripe", "ripe_001.jpg")
    model_path = os.path.join(PROJECT_ROOT, "model", "fruit_quality_model.keras")

    passed_tests = 0
    total_tests = 5

    # ---------------------------------------------------------
    # TEST 1: Preprocessing Module Integration
    # ---------------------------------------------------------
    print("\n[TEST 1/5] Verifying Preprocessing Module...")
    try:
        from preprocessing.preprocess import validate_image_file, load_image_for_model
        assert validate_image_file(test_image_path), "Test image validation failed!"
        tensor = load_image_for_model(test_image_path)
        assert tensor is not None, "Tensor creation returned None!"
        assert tensor.shape == (1, 224, 224, 3), f"Unexpected tensor shape: {tensor.shape}"
        print("  -> Preprocessing module: PASS (Loaded & formatted image tensor)")
        passed_tests += 1
    except Exception as e:
        print(f"  -> Preprocessing module: FAIL ({e})")

    # ---------------------------------------------------------
    # TEST 2: AI Model Integrity & Inference
    # ---------------------------------------------------------
    print("\n[TEST 2/5] Verifying Trained Model File & Direct Inference...")
    try:
        import tensorflow as tf
        assert os.path.isfile(model_path), f"Model file missing at: {model_path}"
        model = tf.keras.models.load_model(model_path)
        preds = model.predict(tensor, verbose=0)[0]
        assert len(preds) == 4, f"Expected 4 class outputs, got {len(preds)}"
        assert np.isclose(np.sum(preds), 1.0, atol=1e-4), "Softmax probabilities do not sum to 1.0"
        print(f"  -> Model inference: PASS (Output probabilities: {preds.round(3)})")
        passed_tests += 1
    except Exception as e:
        print(f"  -> Model inference: FAIL ({e})")

    # ---------------------------------------------------------
    # TEST 3: High-Level Prediction Module
    # ---------------------------------------------------------
    print("\n[TEST 3/5] Verifying Single Image Prediction API...")
    try:
        from prediction.predict import predict_fruit_quality
        res = predict_fruit_quality(test_image_path)
        assert res.get("success") is True, f"Prediction reported failure: {res.get('error')}"
        assert res["predicted_class"] == "ripe", f"Expected 'ripe', got: {res['predicted_class']}"
        print(f"  -> Prediction API: PASS (Predicted: {res['predicted_class'].upper()}, Conf: {res['confidence_percentage']})")
        passed_tests += 1
    except Exception as e:
        print(f"  -> Prediction API: FAIL ({e})")

    # ---------------------------------------------------------
    # TEST 4: Flask Web Application Routes
    # ---------------------------------------------------------
    print("\n[TEST 4/5] Verifying Flask Web Server & Dashboard...")
    try:
        from app import app
        client = app.test_client()

        # Check GET /
        resp_home = client.get("/")
        assert resp_home.status_code == 200, f"GET / returned status {resp_home.status_code}"
        assert "Smart Fruit Quality" in resp_home.text, "Dashboard title missing from HTML response"

        # Check Form Upload POST /
        with open(test_image_path, "rb") as f:
            data = {"action": "upload", "image": (f, "test_apple.jpg")}
            resp_post = client.post("/", data=data, content_type="multipart/form-data")
        assert resp_post.status_code == 200, f"POST / returned status {resp_post.status_code}"
        assert "condition-ripe" in resp_post.text, "Prediction badge missing from rendered HTML"
        print("  -> Flask Web Server: PASS (GET / and POST / rendered successfully)")
        passed_tests += 1
    except Exception as e:
        print(f"  -> Flask Web Server: FAIL ({e})")

    # ---------------------------------------------------------
    # TEST 5: IoT / ESP32 REST API Endpoint Integration
    # ---------------------------------------------------------
    print("\n[TEST 5/5] Verifying IoT / ESP32-CAM REST API Endpoint...")
    try:
        with open(test_image_path, "rb") as f:
            data = {"image": (f, "esp32_sample.jpg")}
            resp_api = client.post("/api/predict", data=data, content_type="multipart/form-data")
        assert resp_api.status_code == 200, f"POST /api/predict returned {resp_api.status_code}"
        json_data = resp_api.json
        assert json_data.get("success") is True, "API reported failure"
        assert "predicted_class" in json_data, "Missing predicted_class in JSON"
        assert "visible_defect" in json_data, "Missing visible_defect in JSON"
        print(f"  -> IoT REST API: PASS (Received JSON: class={json_data['predicted_class']}, conf={json_data['confidence_percentage']})")
        passed_tests += 1
    except Exception as e:
        print(f"  -> IoT REST API: FAIL ({e})")

    # ---------------------------------------------------------
    # FINAL VERDICT
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print(f" INTEGRATION RESULT: {passed_tests}/{total_tests} MODULES PASSED")
    if passed_tests == total_tests:
        print(" VERDICT: SYSTEM IS FULLY INTEGRATED & OPERATIONAL!")
    else:
        print(" VERDICT: SOME MODULES FAILED INTEGRATION CHECK.")
    print("=" * 65)

    return passed_tests == total_tests


if __name__ == "__main__":
    success = run_integration_tests()
    sys.exit(0 if success else 1)
