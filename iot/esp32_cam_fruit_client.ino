/*
 * esp32_cam_fruit_client.ino
 * ---------------------------
 * Arduino Firmware for ESP32-CAM (AI-Thinker Model).
 * 
 * Future IoT Module for the Smart Fruit Quality System.
 * 
 * Hardware Requirements (When Available):
 * 1. ESP32-CAM AI-Thinker board
 * 2. FTDI Programmer / USB-to-TTL converter (set to 5V or 3.3V)
 * 3. Jumper wires
 * 
 * Workflow:
 * 1. Connects to local Wi-Fi.
 * 2. Initializes OV2640 camera sensor.
 * 3. Captures JPEG image buffer.
 * 4. Transmits HTTP POST request to Flask server (/api/predict).
 * 5. Receives and prints the predicted fruit condition and confidence.
 */

#include "esp_camera.h"
#include <WiFi.h>

// ============================================================
// Network Configuration (Update with your Wi-Fi credentials)
// ============================================================
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

// IP address of your laptop running app.py (Find via 'ipconfig' in cmd)
const char* serverIP = "192.168.1.100"; 
const int serverPort = 5000;
const char* serverPath = "/api/predict";

// ============================================================
// Camera Pin Definitions for AI-Thinker ESP32-CAM
// ============================================================
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22


void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n--- ESP32-CAM Smart Fruit Quality Client ---");

  // 1. Camera Configuration
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_VGA;  // 640x480 resolution
  config.jpeg_quality = 12;           // 0-63 (lower means higher quality)
  config.fb_count = 1;

  // Initialize camera
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera initialization failed with error 0x%x\n", err);
    return;
  }
  Serial.println("OV2640 Camera initialized successfully.");

  // 2. Wi-Fi Connection
  Serial.print("Connecting to Wi-Fi: ");
  Serial.println(ssid);
  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nWi-Fi connected!");
  Serial.print("ESP32-CAM Local IP: ");
  Serial.println(WiFi.localIP());

  Serial.println("\nReady! Sending test image in 3 seconds...");
  delay(3000);
  captureAndSendFruitImage();
}

void loop() {
  // Can be triggered by a physical push button or PIR sensor in final hardware setup
  delay(10000);
}

void captureAndSendFruitImage() {
  Serial.println("\n[1/3] Capturing frame from camera...");
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("Camera capture failed!");
    return;
  }
  Serial.printf("Frame captured. Buffer size: %u bytes\n", fb->len);

  Serial.println("[2/3] Connecting to Flask server...");
  WiFiClient client;
  if (!client.connect(serverIP, serverPort)) {
    Serial.println("Connection to Flask server failed!");
    esp_camera_fb_return(fb);
    return;
  }

  // Construct HTTP POST request with multipart boundary
  String boundary = "----ESP32CamBoundary7MA4YWxkTrZu0gW";
  String head = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\"esp32_capture.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n";
  String tail = "\r\n--" + boundary + "--\r\n";

  uint32_t totalLen = head.length() + fb->len + tail.length();

  Serial.println("[3/3] Transmitting image data over HTTP POST...");
  client.println("POST " + String(serverPath) + " HTTP/1.1");
  client.println("Host: " + String(serverIP) + ":" + String(serverPort));
  client.println("Content-Length: " + String(totalLen));
  client.println("Content-Type: multipart/form-data; boundary=" + boundary);
  client.println("Connection: close");
  client.println();

  client.print(head);
  client.write(fb->buf, fb->len);
  client.print(tail);

  // Free camera frame buffer memory
  esp_camera_fb_return(fb);

  // Read response from Flask
  Serial.println("Waiting for server response...");
  long timeout = millis() + 5000;
  while (client.connected() && millis() < timeout) {
    while (client.available()) {
      char c = client.read();
      Serial.print(c);
    }
  }
  client.stop();
  Serial.println("\n--- Image transmission completed ---");
}
