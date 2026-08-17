#include <WiFi.h>
#include <WebServer.h>

// ============================================================
// WIFI CREDENTIALS - EDIT THESE
// ============================================================
const char* ssid     = "Galaxy";
const char* password = "aadarsha1234";

// ============================================================
// RELAY PIN - EDIT THIS to match the orange wire's GPIO
// ============================================================
const int RELAY_PIN = 23;

// If your relay turns ON when GPIO is LOW instead of HIGH,
// set this to true and the logic below will flip automatically.
const bool RELAY_ACTIVE_LOW = true;

WebServer server(80);

void setRelay(bool on) {
  bool level = RELAY_ACTIVE_LOW ? !on : on;
  digitalWrite(RELAY_PIN, level ? HIGH : LOW);
}

void handleOn() {
  setRelay(true);
  server.send(200, "text/plain", "LED ON");
  Serial.println("Relay -> ON");
}

void handleOff() {
  setRelay(false);
  server.send(200, "text/plain", "LED OFF");
  Serial.println("Relay -> OFF");
}

void handleStatus() {
  int state = digitalRead(RELAY_PIN);
  server.send(200, "text/plain", state ? "ON" : "OFF");
}

void setup() {
  Serial.begin(115200);

  pinMode(RELAY_PIN, OUTPUT);
  setRelay(false); // start with LED off

  WiFi.begin(ssid, password);
  Serial.print("Connecting to WiFi");

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.print("Connected! ESP32 IP address: ");
  Serial.println(WiFi.localIP());

  server.on("/led/on", handleOn);
  server.on("/led/off", handleOff);
  server.on("/status", handleStatus);

  server.begin();
  Serial.println("HTTP server started.");
}

void loop() {
  server.handleClient();
}
