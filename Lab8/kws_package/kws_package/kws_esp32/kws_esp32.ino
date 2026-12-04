// Lab 8: Keyword Spotting (KWS) on ESP32
// The laptop sends a 49 x 40 int8 log-mel spectrogram every 0.5 s over serial.
// The ESP32 runs the int8 TensorFlow Lite model and switches the LED on GPIO2.
//
// Board: ESP32 Dev Module, esp32 board package 2.0.x
// Library: TensorFlowLite_ESP32
// Put model_data.h (from the Colab notebook) in this folder before uploading.

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

// ---------------- Settings you can change ----------------
const float THRESHOLD = 0.80f;          // minimum score to act on "on" or "off"
const unsigned long COOLDOWN_MS = 1500;  // ignore new actions for this long after one
const int LED_PIN = 2;
// ---------------------------------------------------------

const int kFrames = 49;
const int kMels = 40;
const int kFeatureBytes = kFrames * kMels;  // 1960
const uint8_t kSync1 = 0xA5;
const uint8_t kSync2 = 0x5A;
const unsigned long kFrameTimeoutMs = 1000;

const char* kLabels[] = {"silence", "unknown", "on", "off"};
const int kNumLabels = 4;
const int kOn = 2;
const int kOff = 3;

const int kArenaSize = 60 * 1024;
alignas(16) static uint8_t tensor_arena[kArenaSize];

static tflite::MicroErrorReporter micro_error_reporter;
static tflite::ErrorReporter* error_reporter = &micro_error_reporter;
static const tflite::Model* model = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;

static int rx_state = 0;  // 0: wait sync1, 1: wait sync2, 2: reading features
static int rx_count = 0;
static unsigned long rx_start = 0;

static bool led_on = false;
static unsigned long last_action_ms = 0;
static bool any_action = false;

void failForever(const char* msg) {
  pinMode(LED_PIN, OUTPUT);
  while (true) {
    Serial.print("ERR ");
    Serial.println(msg);
    for (int i = 0; i < 10; i++) {
      digitalWrite(LED_PIN, HIGH);
      delay(50);
      digitalWrite(LED_PIN, LOW);
      delay(50);
    }
  }
}

void setup() {
  Serial.setRxBufferSize(4096);
  Serial.begin(115200);
  delay(300);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    failForever("model schema version does not match the library");
  }

  // Only the 5 operators the model uses: smaller and faster than AllOpsResolver.
  static tflite::MicroMutableOpResolver<5> resolver;
  if (resolver.AddConv2D() != kTfLiteOk || resolver.AddMaxPool2D() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk || resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddSoftmax() != kTfLiteOk) {
    failForever("could not register operators");
  }

  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kArenaSize,
                                                     error_reporter);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    failForever("arena too small, increase kArenaSize");
  }

  input = interpreter->input(0);
  output = interpreter->output(0);
  if (input->type != kTfLiteInt8 || input->bytes != kFeatureBytes) {
    failForever("input must be int8 49x40, re-export model_data.h from the notebook");
  }
  if (output->type != kTfLiteInt8 || output->dims->data[output->dims->size - 1] != kNumLabels) {
    failForever("output must be int8 with 4 classes");
  }

  Serial.print("READY arena_used=");
  Serial.print(interpreter->arena_used_bytes());
  Serial.print(" arena_size=");
  Serial.print(kArenaSize);
  Serial.print(" model_bytes=");
  Serial.print(g_model_len);
  Serial.print(" threshold=");
  Serial.print(THRESHOLD, 2);
  Serial.print(" cooldown_ms=");
  Serial.println(COOLDOWN_MS);
}

void runInference() {
  unsigned long t0 = micros();
  TfLiteStatus status = interpreter->Invoke();
  unsigned long latency_us = micros() - t0;
  if (status != kTfLiteOk) {
    Serial.println("ERR invoke failed");
    return;
  }

  float scale = output->params.scale;
  int zero_point = output->params.zero_point;
  float scores[kNumLabels];
  int best = 0;
  for (int i = 0; i < kNumLabels; i++) {
    scores[i] = (output->data.int8[i] - zero_point) * scale;
    if (scores[i] > scores[best]) best = i;
  }

  const char* action = "none";
  unsigned long now = millis();
  bool cooling = any_action && (now - last_action_ms < COOLDOWN_MS);
  if ((best == kOn || best == kOff) && scores[best] >= THRESHOLD) {
    if (cooling) {
      action = "cooldown";
    } else {
      bool want_on = (best == kOn);
      if (want_on != led_on) {
        led_on = want_on;
        digitalWrite(LED_PIN, led_on ? HIGH : LOW);
        action = led_on ? "LED_ON" : "LED_OFF";
      } else {
        action = "already";
      }
      last_action_ms = now;
      any_action = true;
    }
  } else if (best == kOn || best == kOff) {
    action = "below_threshold";
  }

  Serial.print("RES label=");
  Serial.print(kLabels[best]);
  Serial.print(" score=");
  Serial.print(scores[best], 2);
  Serial.print(" scores=");
  for (int i = 0; i < kNumLabels; i++) {
    Serial.print(scores[i], 2);
    if (i < kNumLabels - 1) Serial.print(",");
  }
  Serial.print(" action=");
  Serial.print(action);
  Serial.print(" led=");
  Serial.print(led_on ? 1 : 0);
  Serial.print(" t_us=");
  Serial.println(latency_us);
}

void loop() {
  if (rx_state == 2 && millis() - rx_start > kFrameTimeoutMs) {
    rx_state = 0;
    Serial.println("ERR frame timeout");
  }

  while (Serial.available() > 0) {
    uint8_t b = (uint8_t)Serial.read();
    if (rx_state == 0) {
      if (b == kSync1) rx_state = 1;
    } else if (rx_state == 1) {
      if (b == kSync2) {
        rx_state = 2;
        rx_count = 0;
        rx_start = millis();
      } else {
        rx_state = (b == kSync1) ? 1 : 0;
      }
    } else {
      input->data.int8[rx_count++] = (int8_t)b;
      if (rx_count == kFeatureBytes) {
        rx_state = 0;
        runInference();
      }
    }
  }
}
