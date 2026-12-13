/*
  Lab 9: Person Detection using Visual Wake Words (VWW) on ESP32 with Laptop Camera

  The laptop captures webcam frames, converts each frame to 96 x 96 grayscale
  and sends it over USB serial. The ESP32 runs the int8 person detection model
  with TensorFlow Lite Micro (TFLM), switches the on-board LED (GPIO 2) on when
  a person is detected, and sends the person score back to the laptop.

  Serial protocol (921600 baud):
    Laptop -> ESP32 : 0xA5 0x5A followed by 9216 bytes (96 x 96 grayscale, row major)
    Laptop -> ESP32 : 'I' asks the ESP32 to print the model information again
    ESP32 -> Laptop : RES,<person_prob>,<no_person_prob>,<decision>,<invoke_us>,<receive_us>
    ESP32 -> Laptop : ERR,<reason>   when a frame is incomplete or inference fails

  Library: TensorFlowLite_ESP32 (Arduino Library Manager)
  Model:   person_detect_model_data.cpp, copied from the library's person_detection example
*/

#include <TensorFlowLite_ESP32.h>

#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include <esp_heap_caps.h>

#include "person_detect_model_data.h"

// ---------------- Settings ----------------
constexpr uint32_t kBaudRate = 921600;
constexpr int kLedPin = 2;
constexpr float kPersonThreshold = 0.5f;

constexpr int kNumCols = 96;
constexpr int kNumRows = 96;
constexpr int kNumChannels = 1;
constexpr int kImageBytes = kNumCols * kNumRows * kNumChannels;

constexpr int kNotAPersonIndex = 0;
constexpr int kPersonIndex = 1;

constexpr uint8_t kSync0 = 0xA5;
constexpr uint8_t kSync1 = 0x5A;
constexpr uint32_t kFrameTimeoutMs = 2000;

constexpr int kTensorArenaSize = 100 * 1024;

// ---------------- Globals ----------------
namespace {
tflite::ErrorReporter* error_reporter = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
uint8_t* tensor_arena = nullptr;
bool model_ready = false;
uint32_t frames_processed = 0;
}  // namespace

void printModelInfo() {
  Serial.println();
  Serial.println("=== Visual Wake Words person detection (ESP32 + TensorFlow Lite Micro) ===");
  if (!model_ready) {
    Serial.println("Model NOT loaded. Check the messages above.");
    Serial.println("ERR,model_not_loaded");
    return;
  }
  Serial.printf("Model loaded: %d bytes (%.1f KB), schema version %lu\n",
                g_person_detect_model_data_len, g_person_detect_model_data_len / 1024.0f,
                (unsigned long)model->version());
  Serial.printf("Tensor arena: %d bytes allocated, %u bytes used (%.1f KB)\n",
                kTensorArenaSize, (unsigned)interpreter->arena_used_bytes(),
                interpreter->arena_used_bytes() / 1024.0f);
  Serial.printf("Input tensor: %d x %d x %d int8 (scale %.6f, zero point %ld)\n",
                input->dims->data[1], input->dims->data[2], input->dims->data[3],
                input->params.scale, (long)input->params.zero_point);
  Serial.printf("Output tensor: %d classes int8 (scale %.6f, zero point %ld)\n",
                output->dims->data[1], output->params.scale, (long)output->params.zero_point);
  Serial.printf("Free heap after setup: %u bytes\n", (unsigned)ESP.getFreeHeap());
  Serial.printf("Sketch size in flash: %u bytes\n", (unsigned)ESP.getSketchSize());
  Serial.printf("Person threshold: %.2f, LED on GPIO %d\n", kPersonThreshold, kLedPin);

  Serial.printf("INFO,model_bytes,%d\n", g_person_detect_model_data_len);
  Serial.printf("INFO,arena_bytes,%d\n", kTensorArenaSize);
  Serial.printf("INFO,arena_used,%u\n", (unsigned)interpreter->arena_used_bytes());
  Serial.printf("INFO,free_heap,%u\n", (unsigned)ESP.getFreeHeap());
  Serial.printf("INFO,sketch_bytes,%u\n", (unsigned)ESP.getSketchSize());
  Serial.printf("INFO,threshold,%.2f\n", kPersonThreshold);
  Serial.println("READY");
}

bool loadModel() {
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  model = tflite::GetModel(g_person_detect_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("Model schema version %lu does not match supported version %d\n",
                  (unsigned long)model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  tensor_arena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (tensor_arena == nullptr) {
    Serial.printf("Could not allocate a tensor arena of %d bytes\n", kTensorArenaSize);
    return false;
  }

  static tflite::MicroMutableOpResolver<5> op_resolver;
  op_resolver.AddAveragePool2D();
  op_resolver.AddConv2D();
  op_resolver.AddDepthwiseConv2D();
  op_resolver.AddReshape();
  op_resolver.AddSoftmax();

  static tflite::MicroInterpreter static_interpreter(model, op_resolver, tensor_arena,
                                                     kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors() failed. Increase kTensorArenaSize.");
    return false;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  if (input->type != kTfLiteInt8 || input->bytes != kImageBytes) {
    Serial.printf("Unexpected input tensor: type %d, %u bytes\n", input->type, (unsigned)input->bytes);
    return false;
  }
  return true;
}

bool readFrameIntoInput() {
  // Reads 9216 grayscale bytes straight into the input tensor.
  size_t received = Serial.readBytes((char*)input->data.int8, kImageBytes);
  if (received != (size_t)kImageBytes) {
    Serial.printf("ERR,incomplete_frame,%u\n", (unsigned)received);
    return false;
  }
  // uint8 pixel (0..255) to int8 model input (-128..127): subtract 128, same as XOR 0x80.
  for (int i = 0; i < kImageBytes; i++) {
    input->data.int8[i] = (int8_t)(((uint8_t)input->data.int8[i]) ^ 0x80);
  }
  return true;
}

void handleFrame() {
  uint32_t t_receive_start = micros();
  if (!readFrameIntoInput()) {
    return;
  }
  uint32_t receive_us = micros() - t_receive_start;

  uint32_t t_invoke_start = micros();
  TfLiteStatus status = interpreter->Invoke();
  uint32_t invoke_us = micros() - t_invoke_start;

  if (status != kTfLiteOk) {
    Serial.println("ERR,invoke_failed");
    return;
  }

  int8_t person_q = output->data.int8[kPersonIndex];
  int8_t no_person_q = output->data.int8[kNotAPersonIndex];
  float person_prob = (person_q - output->params.zero_point) * output->params.scale;
  float no_person_prob = (no_person_q - output->params.zero_point) * output->params.scale;

  bool person = person_prob >= kPersonThreshold;
  digitalWrite(kLedPin, person ? HIGH : LOW);
  frames_processed++;

  Serial.printf("RES,%.4f,%.4f,%d,%lu,%lu\n", person_prob, no_person_prob, person ? 1 : 0,
                (unsigned long)invoke_us, (unsigned long)receive_us);
}

void setup() {
  pinMode(kLedPin, OUTPUT);
  digitalWrite(kLedPin, LOW);

  Serial.setRxBufferSize(kImageBytes + 1024);
  Serial.begin(kBaudRate);
  Serial.setTimeout(kFrameTimeoutMs);
  delay(500);

  model_ready = loadModel();
  printModelInfo();
}

void loop() {
  if (Serial.available() <= 0) {
    delay(1);
    return;
  }

  int b = Serial.read();
  if (b == 'I') {
    printModelInfo();
    return;
  }
  if (b != kSync0) {
    return;
  }

  uint32_t t_wait = millis();
  while (Serial.available() <= 0) {
    if (millis() - t_wait > kFrameTimeoutMs) {
      Serial.println("ERR,missing_sync");
      return;
    }
    delay(1);
  }
  if (Serial.read() != kSync1) {
    return;
  }

  if (!model_ready) {
    Serial.println("ERR,model_not_loaded");
    return;
  }
  handleFrame();
}
