"""Lab 8 laptop side: microphone -> log-mel features -> ESP32 over serial.

The laptop only listens and computes features. The ESP32 runs the model and drives the LED.

Usage:
    python laptop_kws.py --port COM5
    python laptop_kws.py --list-devices
"""

import argparse
import json
import os
import sys
import threading
import time

import numpy as np
import serial
import sounddevice as sd

SYNC = bytes([0xA5, 0x5A])
HOP_SECONDS = 0.5


def load_meta(path):
    with open(path) as f:
        return json.load(f)


class Features:
    """Same log-mel computation as cell 3 of kws_esp32.ipynb."""

    def __init__(self, meta):
        self.sample_rate = meta["sample_rate"]
        self.clip_samples = meta["clip_samples"]
        self.frame_len = meta["frame_len"]
        self.frame_step = meta["frame_step"]
        self.n_fft = meta["n_fft"]
        self.n_mels = meta["n_mels"]
        self.fmin = meta["fmin"]
        self.fmax = meta["fmax"]
        self.n_frames = meta["n_frames"]
        self.mean = meta["feat_mean"]
        self.std = meta["feat_std"]
        self.in_scale = meta["input_scale"]
        self.in_zp = meta["input_zero_point"]
        self.mel_fb = self._mel_filterbank()
        self.window = np.hanning(self.frame_len).astype(np.float32)
        self.idx = (np.arange(self.frame_len)[None, :]
                    + self.frame_step * np.arange(self.n_frames)[:, None])

    @staticmethod
    def _hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    @staticmethod
    def _mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    def _mel_filterbank(self):
        fft_freqs = np.linspace(0, self.sample_rate / 2, self.n_fft // 2 + 1)
        mel_pts = np.linspace(self._hz_to_mel(self.fmin), self._hz_to_mel(self.fmax), self.n_mels + 2)
        hz_pts = self._mel_to_hz(mel_pts)
        fb = np.zeros((self.n_fft // 2 + 1, self.n_mels), dtype=np.float32)
        for i in range(self.n_mels):
            lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
            up = (fft_freqs - lo) / (mid - lo)
            down = (hi - fft_freqs) / (hi - mid)
            fb[:, i] = np.maximum(0.0, np.minimum(up, down))
        return fb

    def log_mel(self, audio):
        audio = np.asarray(audio, dtype=np.float32)
        frames = audio[..., self.idx] * self.window
        spec = np.abs(np.fft.rfft(frames, n=self.n_fft, axis=-1)) ** 2
        mel = spec.astype(np.float32) @ self.mel_fb
        return np.log(mel + 1e-6).astype(np.float32)

    def to_int8(self, audio):
        x = (self.log_mel(audio) - self.mean) / self.std
        q = np.round(x / self.in_scale + self.in_zp)
        return np.clip(q, -128, 127).astype(np.int8)


def resample_to(x, n_out):
    """FFT resampling (ideal low-pass), used only when the mic cannot open at 16 kHz."""
    if len(x) == n_out:
        return x
    spec = np.fft.rfft(x)
    keep = n_out // 2 + 1
    if keep <= len(spec):
        spec = spec[:keep]
    else:
        spec = np.pad(spec, (0, keep - len(spec)))
    return (np.fft.irfft(spec, n=n_out) * (n_out / len(x))).astype(np.float32)


class Mic:
    def __init__(self, target_rate, device=None):
        self.lock = threading.Lock()
        self.rate = target_rate
        try:
            sd.check_input_settings(device=device, samplerate=target_rate, channels=1)
        except Exception:
            info = sd.query_devices(device, "input")
            self.rate = int(info["default_samplerate"])
            print(f"Microphone cannot record at {target_rate} Hz, using {self.rate} Hz and resampling")
        self.buffer = np.zeros(self.rate, dtype=np.float32)
        self.stream = sd.InputStream(device=device, samplerate=self.rate, channels=1,
                                     dtype="float32", blocksize=int(self.rate * 0.05),
                                     callback=self._callback)

    def _callback(self, indata, frames, time_info, status):
        data = indata[:, 0]
        with self.lock:
            if len(data) >= len(self.buffer):
                self.buffer[:] = data[-len(self.buffer):]
            else:
                self.buffer = np.roll(self.buffer, -len(data))
                self.buffer[-len(data):] = data

    def last_second(self):
        with self.lock:
            return self.buffer.copy()


def find_port(port_arg):
    if port_arg.lower() != "auto":
        return port_arg
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    usb_serial_chips = (0x10C4, 0x1A86, 0x0403, 0x303A)
    known = [p for p in ports if p.vid in usb_serial_chips]
    pick = known or ports
    if not pick:
        return None
    print(f"Using port {pick[0].device} ({pick[0].description})")
    return pick[0].device


def open_serial(port, baud):
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.timeout = 0.05
    ser.dtr = False
    ser.rts = False
    ser.open()
    try:
        ser.rts = True
        time.sleep(0.1)
        ser.rts = False
        ser.dtr = False
    except (OSError, serial.SerialException):
        pass
    return ser


def wait_ready(ser, seconds=6.0):
    end = time.time() + seconds
    while time.time() < end:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if not line:
            continue
        if line.startswith("READY") or line.startswith("ERR"):
            print("ESP32:", line)
            return line.startswith("READY")
    print("ESP32: no READY line seen. If nothing works, press EN on the board and run again.")
    return False


def reconnect(ser, port, baud):
    try:
        ser.close()
    except Exception:
        pass
    while True:
        time.sleep(2.0)
        try:
            found = find_port(port)
            if found is None:
                raise serial.SerialException("no serial port found")
            ser = open_serial(found, baud)
            wait_ready(ser)
            print("Reconnected. Listening again...")
            return ser
        except (serial.SerialException, OSError) as e:
            print(f"  Still cannot open {port}: {e}. Check the USB cable. Retrying...")


def read_result(ser, seconds=2.5):
    end = time.time() + seconds
    while time.time() < end:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line.startswith("RES"):
            return dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
        if line.startswith("ERR") or line.startswith("READY"):
            print("ESP32:", line)
    return None


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Stream log-mel features from the laptop mic to the ESP32")
    ap.add_argument("--port", help="serial port, for example COM5 or /dev/ttyUSB0, or auto")
    ap.add_argument("--meta", default=os.path.join(here, "kws_meta.json"))
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--device", default=None, help="microphone device number or name")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return
    if not args.port:
        ap.error("--port is required (for example --port COM5)")
    if not os.path.exists(args.meta):
        sys.exit(f"Cannot find {args.meta}. Copy kws_meta.json from Colab into the laptop folder.")

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    meta = load_meta(args.meta)
    feats = Features(meta)

    port = find_port(args.port)
    if port is None:
        sys.exit("No serial port found. Plug in the ESP32 with a data USB cable.")
    try:
        ser = open_serial(port, args.baud)
    except serial.SerialException as e:
        sys.exit(f"could not open port {port}: {e}\nClose the Arduino Serial Monitor and check the port name.")
    wait_ready(ser)

    try:
        mic = Mic(feats.sample_rate, device)
        mic.stream.start()
    except Exception as e:
        ser.close()
        sys.exit(f"Cannot open the microphone: {e}\n"
                 "Allow microphone access for Terminal/Python in system settings, "
                 "or pick a device with --list-devices and --device N.")
    time.sleep(1.0)
    print("Listening... say \"on\" or \"off\" about 30 cm from the mic. Press Ctrl+C to stop.")
    print(f"{'time':>7}  {'level':>7}  {'label':<8} {'score':>5}  {'action':<16} LED  latency")

    t_start = time.time()
    next_tick = time.time()
    try:
        while True:
            next_tick += HOP_SECONDS
            audio = mic.last_second()
            audio = resample_to(audio, feats.clip_samples)
            rms = float(np.sqrt(np.mean(audio ** 2)) + 1e-9)
            level_db = 20 * np.log10(rms)
            q = feats.to_int8(audio)
            try:
                ser.reset_input_buffer()
                ser.write(SYNC + q.tobytes())
                res = read_result(ser)
            except (serial.SerialException, OSError) as e:
                print(f"Serial connection lost ({e}). Reconnecting...")
                ser = reconnect(ser, args.port, args.baud)
                next_tick = time.time()
                continue
            t = time.time() - t_start
            if res is None:
                print(f"{t:7.1f}  {level_db:5.0f}dB  (no reply from ESP32)")
            else:
                led = "ON " if res.get("led") == "1" else "off"
                mark = "  <-- LED changed" if res.get("action") in ("LED_ON", "LED_OFF") else ""
                lat = int(res.get("t_us", "0"))
                print(f"{t:7.1f}  {level_db:5.0f}dB  {res.get('label', '?'):<8} {float(res.get('score', 0)):5.2f}"
                      f"  {res.get('action', '?'):<16} {led}  {lat} us{mark}")
            delay = next_tick - time.time()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.time()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        mic.stream.stop()
        ser.close()


if __name__ == "__main__":
    main()
