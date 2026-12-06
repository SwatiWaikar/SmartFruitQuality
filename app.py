"""
app.py
------
Flask Web Application for the Smart Fruit Quality Detection and Classification System.

Features:
- Web dashboard to upload fruit images and trigger AI classification
- Real-time image preview
- Integration with laptop webcam for direct browser snapshot analysis
- Clean presentation of Condition, Confidence, and Defect Status
- REST API endpoint (/api/predict) for external / future IoT HTTP requests
"""

import os
import sys
import time
from flask import Flask, render_template, request, jsonify, redirect, url_for
from werkzeug.utils import secure_filename

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from prediction.predict import predict_fruit_quality
from prediction.webcam_predict import capture_snapshot

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = os.path.join(PROJECT_ROOT, "static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload size

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def allowed_file(filename):
    """Check if the uploaded file has an allowed image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def index():
    """Main dashboard route. Handles image upload, analysis, and rendering."""
    result = None
    image_url = None
    error_message = None

    if request.method == "POST":
        action = request.form.get("action", "upload")

        # Handle Direct Webcam Capture
        if action == "webcam":
            webcam_filename = f"webcam_{int(time.time())}.jpg"
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], webcam_filename)
            res = capture_snapshot(camera_index=0, save_path=save_path)
            if res.get("success"):
                result = res
                image_url = url_for("static", filename=f"uploads/{webcam_filename}")
            else:
                error_message = res.get("error", "Webcam capture failed.")

        # Handle File Upload
        else:
            if "image" not in request.files:
                error_message = "No image file provided in the request."
            else:
                file = request.files["image"]
                if file.filename == "":
                    error_message = "No file was selected for upload."
                elif file and allowed_file(file.filename):
                    filename = secure_filename(file.filename)
                    # Add timestamp to avoid browser cache issues
                    unique_filename = f"{int(time.time())}_{filename}"
                    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
                    file.save(filepath)

                    # Run prediction
                    res = predict_fruit_quality(filepath)
                    if res.get("success"):
                        result = res
                        image_url = url_for("static", filename=f"uploads/{unique_filename}")
                    else:
                        error_message = res.get("error", "AI analysis failed.")
                else:
                    error_message = f"Unsupported file format. Please upload one of: {', '.join(ALLOWED_EXTENSIONS)}"

    return render_template(
        "index.html",
        result=result,
        image_url=image_url,
        error_message=error_message
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    REST API endpoint for IoT / ESP32-CAM / mobile integration.
    Accepts multipart/form-data with 'image' field and returns JSON.
    """
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No 'image' file provided"}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Invalid or missing file"}), 400

    filename = secure_filename(file.filename)
    unique_filename = f"iot_{int(time.time())}_{filename}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
    file.save(filepath)

    res = predict_fruit_quality(filepath)
    # Add defect detection field for schema completeness
    res["visible_defect"] = "Not evaluated (Requires specialized defect dataset)"
    res["image_url"] = f"/static/uploads/{unique_filename}"
    return jsonify(res)


@app.route("/api/status", methods=["GET"])
def api_status():
    """Health check endpoint."""
    return jsonify({
        "status": "online",
        "system": "Smart Fruit Quality Detection and Classification System",
        "model": "MobileNetV2 (Transfer Learning)",
        "classes": ["fresh", "overripe", "ripe", "spoiled"]
    })


if __name__ == "__main__":
    print("=" * 60)
    print(" Starting Smart Fruit Quality Web Dashboard...")
    print(" Server available at: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=False)
