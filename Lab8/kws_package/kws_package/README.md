# Lab 8 package: Keyword Spotting (KWS) on ESP32

```
kws_esp32.ipynb            Colab notebook (train, int8 quantize, export)
kws_esp32/kws_esp32.ino    ESP32 sketch (runs the model, drives the LED on GPIO2)
laptop/laptop_kws.py       Laptop microphone script (features over serial)
```

## Steps

1. Run `kws_esp32.ipynb` in Colab (Runtime > Run all). Download `model_data.h` and `kws_meta.json` from cell 9.
2. Copy `model_data.h` into `kws_esp32/`. Copy `kws_meta.json` into `laptop/`.
3. Arduino IDE: board "ESP32 Dev Module", esp32 board package 2.0.x, library TensorFlowLite_ESP32. Upload `kws_esp32.ino`.
4. Serial Monitor at 115200 baud, press EN, note the `READY arena_used=...` line. Close the Serial Monitor.
5. In the `laptop` folder:

```
pip install numpy sounddevice pyserial
python laptop_kws.py --port COM5
```

## Settings in the sketch

| Setting | Default | Meaning |
|---|---|---|
| `THRESHOLD` | 0.80 | Minimum score for "on" or "off" to switch the LED. Try 0.70 and 0.90. |
| `COOLDOWN_MS` | 1500 | After one LED action, new actions are ignored for this long. |
| `kArenaSize` | 60 KB | Working memory for the model. The model needs about 22 KB. |

## Reading the laptop output

```
   time    level  label    score  action           LED  latency
   12.5    -24dB  on        0.94  LED_ON           ON   ... us  <-- LED changed
```

* `level`: loudness of the last second (dB relative to full scale). Silence is usually below -50 dB.
* `action`: `LED_ON` / `LED_OFF` (switched), `already` (LED was already in that state),
  `cooldown` (ignored because of the cooldown), `below_threshold` (score too low), `none` (silence or unknown).
* `latency`: time of one model run on the ESP32, in microseconds. Use this for Table 1.

## Notes

* The notebook quantizes Dense layers with one scale per layer. The TensorFlowLite_ESP32 1.0.0 library
  reads only one scale for Dense layers, so per-channel Dense weights (the default in new TensorFlow)
  would give wrong scores on the board. Cell 7 prints `FULLY_CONNECTED weight scales: 1 -> OK` when this is correct.
* If your microphone cannot record at 16 kHz, the script records at the device rate and resamples.
* `python laptop_kws.py --list-devices` lists microphones. Pick one with `--device N`.
