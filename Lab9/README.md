# Lab 9: Person Detection using Visual Wake Words (VWW) on ESP32 with Laptop Camera

Setup: MacBook (webcam + Python) connected over USB to an ESP32 dev board (Arduino IDE).

```
MacBook webcam -> Python: crop, grayscale, 96 x 96 -> USB serial 921600 baud -> ESP32
ESP32: TensorFlow Lite Micro (TFLM) inference -> LED on GPIO 2 -> "RES,score,..." -> Python window
```

## Files

| File | Purpose |
|---|---|
| `vww_person_detection_serial/vww_person_detection_serial.ino` | ESP32 sketch: loads the model, receives frames, runs inference, drives the LED, returns the score |
| `vww_person_detection_serial/person_detect_model_data.cpp/.h` | int8 person detection model (300,568 bytes), from the TensorFlowLite_ESP32 library example |
| `vww_host.py` | Laptop program: webcam capture, preprocessing, serial transfer, live display, scene recording, results |
| `scenes.csv` | The 12 test scenes and their ground truth. Edit it to change the scenes |
| `requirements.txt` | Python packages |

## Part A: Upload the sketch to the ESP32 (Arduino IDE)

1. Arduino IDE > Settings > Additional boards manager URLs, add:
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
2. Boards Manager: search `esp32` (by Espressif Systems), choose version **2.0.17**, Install.
   The TensorFlowLite_ESP32 library does not compile on the 3.x board packages.
3. Library Manager: search `TensorFlowLite_ESP32`, install version 1.0.0.
4. Open `vww_person_detection_serial/vww_person_detection_serial.ino`.
5. Tools > Board > esp32 > **ESP32 Dev Module**.
6. Tools > Port > the `/dev/cu.usbserial-...` (or `/dev/cu.wchusbserial...` or `/dev/cu.SLAB_USBtoUART`) port.
7. Click Upload. If it stays on `Connecting.....`, hold the BOOT button until writing starts.
8. Open Serial Monitor, set **921600 baud**, press the EN (RST) button on the board. You should see:

```
=== Visual Wake Words person detection (ESP32 + TensorFlow Lite Micro) ===
Model loaded: 300568 bytes (293.5 KB), schema version 3
Tensor arena: 102400 bytes allocated, ... bytes used (... KB)
...
READY
```

Take a screenshot of this for the record (Expected Output 1). Then **close the Serial Monitor**, because the Python program needs the port.

## Part B: Run the laptop program (Terminal)

Unzip the folder into Downloads, then run:

```
cd ~/Downloads/lab9
/opt/homebrew/bin/python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python vww_host.py
```

On the first run macOS asks for camera access for Terminal. Allow it and run `python vww_host.py` again.

The port is detected automatically. To set it yourself: `python vww_host.py --port /dev/cu.usbserial-0001`

## Using the live window

The top banner shows the ESP32 decision (green PERSON / red NO PERSON), the person score and the inference time. The bar shows the score with a white line at the 0.5 threshold. The inset at the bottom right is the exact 96 x 96 image sent to the ESP32. The on-board blue LED follows the decision.

The bottom line tells you which test scene to set up next. For each scene:

1. Set up the scene in front of the webcam.
2. Press **SPACE** and hold still. The next 5 frames are recorded, and the majority decision is used.
3. The program moves to the next scene.

Other keys: **S** skip scene, **B** undo the last recorded scene, **Q** quit and write results.

## Output

Each run creates `results/run_YYYYMMDD_HHMMSS/` with:

| File | Contents |
|---|---|
| `results.md` | Resource usage table, observation table, scene and frame accuracy, confusion matrix, precision, recall, and the scenes to use for the failure analysis |
| `observations.csv` | Observation table as CSV |
| `frames_log.csv` | Every frame: scores, decision, inference time, round trip time |
| `resource_usage.txt` | Model information printed by the ESP32 at startup |
| `snapshots/` | For each scene, the camera image and the 96 x 96 input the ESP32 saw |

## Notes

- Expect a low frame rate. The library uses the reference (non-optimized) TFLM kernels, so one inference on a plain ESP32 can take from a few hundred milliseconds to a few seconds. The measured value goes into `results.md`.
- "Photo of a person on a phone screen" is labeled `No person` because no real person is in view. The model cannot tell a photo from a real person, so this scene is a likely failure case. If your instructor wants it treated as `Person`, change the label in `scenes.csv`.
- The LED is active high on GPIO 2 (standard ESP32 DevKit). If your board has no LED on GPIO 2, connect an LED with a 220 ohm resistor from GPIO 2 to GND.

## Troubleshooting

| Problem | Fix |
|---|---|
| `fatal error: esp32/rom/lldesc.h` or flatbuffers errors while compiling | Board package is 3.x. Install esp32 2.0.17 in Boards Manager |
| `No READY message from the ESP32` | Close the Arduino Serial Monitor, then run the program again |
| `Resource busy` on the port | The Arduino Serial Monitor is still open. Close it |
| `Could not find the ESP32 serial port` | Run `ls /dev/cu.*` and pass the port with `--port` |
| Garbled text in Serial Monitor | Set the Serial Monitor to 921600 baud |
| `NO REPLY FROM ESP32` banner | Press EN on the board, then restart the program |
