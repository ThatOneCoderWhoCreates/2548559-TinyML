"""
Lab 9: Person Detection using Visual Wake Words (VWW) on ESP32 with Laptop Camera
Laptop side program.

What it does
  1. Opens the ESP32 serial port and waits for the model information block (READY).
  2. Captures webcam frames, center crops to a square, converts to 96 x 96 grayscale.
  3. Sends each frame to the ESP32 (0xA5 0x5A + 9216 bytes) and reads back the score.
  4. Shows the live camera image with the score and the ESP32 decision.
  5. Guides you through the test scenes in scenes.csv and records an observation
     table, accuracy and resource usage in a results folder.

Keys in the video window
  SPACE  record the current test scene (uses the next 5 frames)
  S      skip the current test scene
  B      undo the last recorded scene
  Q/ESC  quit and write results
"""

import argparse
import csv
import os
import platform
import statistics
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import serial
from serial.tools import list_ports

SYNC = b"\xA5\x5A"
IMG_SIZE = 96
FRAME_BYTES = IMG_SIZE * IMG_SIZE

# USB to UART bridge chips used on ESP32 boards: CP210x, CH340/CH9102, FTDI, Espressif native USB
KNOWN_USB_VIDS = {0x10C4, 0x1A86, 0x0403, 0x303A}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_SCENES = [
    ("Person near (about 0.5 m, face and shoulders)", "Person"),
    ("Person at medium distance (about 1.5 m, upper body)", "Person"),
    ("Person far (about 3 m, full body)", "Person"),
    ("Partial person (only half of the face or body in frame)", "Person"),
    ("Person in side view (profile)", "Person"),
    ("Person in low light (room lights off)", "Person"),
    ("Two people in view", "Person"),
    ("Empty scene (room background, nobody in view)", "No person"),
    ("Empty scene in low light", "No person"),
    ("Photo of a person on a phone screen (no real person in view)", "No person"),
    ("Chair with a jacket on it (person-like object)", "No person"),
    ("Empty scene with a cluttered background", "No person"),
]


# ---------------------------------------------------------------- helpers

def log(msg):
    print(msg, flush=True)


def find_esp32_port():
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid in KNOWN_USB_VIDS:
            return p.device
    for p in ports:
        name = (p.device or "").lower()
        if "usbserial" in name or "wchusbserial" in name or "slab_usbtouart" in name or "usbmodem" in name:
            return p.device
    log("Could not find the ESP32 serial port automatically. Ports found:")
    for p in ports:
        log(f"  {p.device}  {p.description}")
    log("Run again with --port <device>, for example --port /dev/cu.usbserial-0001")
    sys.exit(1)


def load_scenes(path):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scene", "ground_truth"])
            for scene, gt in DEFAULT_SCENES:
                w.writerow([scene, gt])
    scenes = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            gt = row["ground_truth"].strip()
            if gt.lower() not in ("person", "no person"):
                log(f"scenes.csv: ground_truth must be 'Person' or 'No person', got '{gt}'")
                sys.exit(1)
            scenes.append((row["scene"].strip(), "Person" if gt.lower() == "person" else "No person"))
    return scenes


def preprocess(frame_bgr):
    """Center crop to a square, convert to grayscale, resize to 96 x 96."""
    h, w = frame_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = frame_bgr[y0:y0 + side, x0:x0 + side]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(small, dtype=np.uint8), (x0, y0, side)


class ESP32Link:
    def __init__(self, port, baud):
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = baud
        self.ser.timeout = 0.1
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()
        self.reset_board()
        self.info = {}
        self.info_lines = []

    def reset_board(self):
        # Pulse EN low through the auto-reset circuit (RTS) with IO0 high (DTR off),
        # so the ESP32 restarts into the sketch and prints the model information.
        try:
            self.ser.dtr = False
            self.ser.rts = True
            time.sleep(0.1)
            self.ser.rts = False
        except (OSError, serial.SerialException):
            pass
        time.sleep(0.05)
        self.ser.reset_input_buffer()

    def readline(self, timeout):
        deadline = time.time() + timeout
        buf = b""
        while time.time() < deadline:
            chunk = self.ser.readline()
            if chunk:
                buf += chunk
                if buf.endswith(b"\n"):
                    return buf.decode("ascii", errors="ignore").strip()
        return None

    def wait_ready(self, timeout=12.0):
        log("Waiting for the ESP32 to report READY ...")
        start = time.time()
        asked = False
        while time.time() - start < timeout:
            if not asked and time.time() - start > 3.0:
                self.ser.write(b"I")
                asked = True
            line = self.readline(0.5)
            if line is None or line == "":
                continue
            if line.startswith("ERR,model_not_loaded"):
                log("[ESP32] " + line)
                log("The model did not load on the ESP32. Open the Arduino Serial Monitor to read the error.")
                sys.exit(1)
            if line.startswith("INFO,"):
                parts = line.split(",")
                if len(parts) >= 3:
                    self.info[parts[1]] = parts[2]
                continue
            if line == "READY":
                log("[ESP32] READY")
                return True
            if line.startswith("==="):
                self.info_lines = []
            self.info_lines.append(line)
            log("[ESP32] " + line)
        log("No READY message from the ESP32. Check the port, the baud rate (921600) and that the sketch is uploaded.")
        return False

    def infer(self, img96, timeout=15.0):
        self.ser.reset_input_buffer()
        self.ser.write(SYNC + img96.tobytes())
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.readline(max(0.05, deadline - time.time()))
            if line is None:
                break
            if line.startswith("RES,"):
                p = line.split(",")
                return {
                    "person": float(p[1]),
                    "no_person": float(p[2]),
                    "decision": "Person" if p[3] == "1" else "No person",
                    "invoke_ms": int(p[4]) / 1000.0,
                    "receive_ms": int(p[5]) / 1000.0,
                }
            if line.startswith("ERR,"):
                log("[ESP32] " + line)
                return None
            if line:
                log("[ESP32] " + line)
        return None

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass


def draw_overlay(frame, crop_box, img96, res, stats, scene_text, rec_text, threshold):
    out = frame.copy()
    h, w = out.shape[:2]
    x0, y0, side = crop_box
    cv2.rectangle(out, (x0, y0), (x0 + side - 1, y0 + side - 1), (200, 200, 200), 1)

    if res is None:
        color = (0, 165, 255)
        label = "NO REPLY FROM ESP32"
        score = 0.0
    else:
        person = res["decision"] == "Person"
        color = (0, 170, 0) if person else (0, 0, 200)
        label = "PERSON" if person else "NO PERSON"
        score = res["person"]

    cv2.rectangle(out, (0, 0), (w, 70), color, -1)
    cv2.putText(out, label, (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(out, f"person score {score:.3f}", (w - 280, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    if res is not None:
        cv2.putText(out, f"ESP32 inference {res['invoke_ms']:.0f} ms", (w - 280, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    bar_x, bar_y, bar_w, bar_h = 12, 80, w - 24, 16
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + int(bar_w * score), bar_y + bar_h), color, -1)
    tx = bar_x + int(bar_w * threshold)
    cv2.line(out, (tx, bar_y - 3), (tx, bar_y + bar_h + 3), (255, 255, 255), 2)

    inset = cv2.resize(img96, (160, 160), interpolation=cv2.INTER_NEAREST)
    inset = cv2.cvtColor(inset, cv2.COLOR_GRAY2BGR)
    ix, iy = w - 170, h - 190
    out[iy:iy + 160, ix:ix + 160] = inset
    cv2.rectangle(out, (ix - 1, iy - 1), (ix + 160, iy + 160), (255, 255, 255), 1)
    cv2.putText(out, "ESP32 input 96x96", (ix, iy + 176), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)

    cv2.rectangle(out, (0, h - 70), (w - 180, h), (0, 0, 0), -1)
    cv2.putText(out, scene_text, (10, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, rec_text, (10, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, stats, (10, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    return out


def summarize(values):
    if not values:
        return None
    return {
        "mean": statistics.mean(values),
        "min": min(values),
        "max": max(values),
        "std": statistics.pstdev(values),
    }


def write_observations(path, observations):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["no", "scene", "ground_truth", "mean_person_score", "min_person_score",
                    "max_person_score", "frames_person", "frames_total", "decision", "correct",
                    "mean_inference_ms"])
        for i, o in enumerate(observations, 1):
            w.writerow([i, o["scene"], o["ground_truth"], f"{o['mean_score']:.3f}",
                        f"{o['min_score']:.3f}", f"{o['max_score']:.3f}", o["frames_person"],
                        o["frames_total"], o["decision"], "Yes" if o["correct"] else "No",
                        f"{o['mean_infer']:.1f}"])


def write_results(path, info, observations, infer_ms, receive_ms, rtt_ms, fps_values, threshold, n_frames):
    lines = []
    lines.append("# Lab 9 Results: Visual Wake Words Person Detection on ESP32")
    lines.append("")
    lines.append(f"Run date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("## Resource usage")
    lines.append("")
    lines.append("| Quantity | Value |")
    lines.append("|---|---|")

    def kb(v):
        return f"{int(v):,} bytes ({int(v) / 1024:.1f} KB)"

    if "model_bytes" in info:
        lines.append(f"| Model size (int8 TFLite flatbuffer) | {kb(info['model_bytes'])} |")
    if "arena_bytes" in info:
        lines.append(f"| Tensor arena allocated | {kb(info['arena_bytes'])} |")
    if "arena_used" in info:
        lines.append(f"| Tensor arena used | {kb(info['arena_used'])} |")
    if "free_heap" in info:
        lines.append(f"| Free heap after setup | {kb(info['free_heap'])} |")
    if "sketch_bytes" in info:
        lines.append(f"| Sketch size in flash | {kb(info['sketch_bytes'])} |")
    s = summarize(infer_ms)
    if s:
        lines.append(f"| Inference time on ESP32 (mean, min, max) | {s['mean']:.1f} ms, {s['min']:.1f} ms, {s['max']:.1f} ms |")
    s = summarize(receive_ms)
    if s:
        lines.append(f"| Frame receive time on ESP32 (mean) | {s['mean']:.1f} ms |")
    s = summarize(rtt_ms)
    if s:
        lines.append(f"| Laptop round trip per frame (mean) | {s['mean']:.1f} ms |")
    s = summarize(fps_values)
    if s:
        lines.append(f"| End-to-end frame rate (mean) | {s['mean']:.2f} FPS |")
    lines.append(f"| Frames processed in this run | {len(infer_ms)} |")
    lines.append("")

    lines.append("## Observation table")
    lines.append("")
    lines.append(f"Each scene was recorded over {n_frames} consecutive frames. Decision is the majority "
                 f"decision of the ESP32 over those frames (threshold {threshold:.2f} on the person score).")
    lines.append("")
    lines.append("| No. | Scene | Ground truth | Mean person score | Frames detected as person | ESP32 decision | Correct |")
    lines.append("|---|---|---|---|---|---|---|")
    for i, o in enumerate(observations, 1):
        lines.append(f"| {i} | {o['scene']} | {o['ground_truth']} | {o['mean_score']:.3f} | "
                     f"{o['frames_person']}/{o['frames_total']} | {o['decision']} | {'Yes' if o['correct'] else 'No'} |")
    lines.append("")

    if observations:
        total = len(observations)
        correct = sum(o["correct"] for o in observations)
        tp = sum(o["ground_truth"] == "Person" and o["decision"] == "Person" for o in observations)
        tn = sum(o["ground_truth"] == "No person" and o["decision"] == "No person" for o in observations)
        fp = sum(o["ground_truth"] == "No person" and o["decision"] == "Person" for o in observations)
        fn = sum(o["ground_truth"] == "Person" and o["decision"] == "No person" for o in observations)
        frame_total = sum(o["frames_total"] for o in observations)
        frame_correct = sum(o["frames_correct"] for o in observations)

        lines.append("## Accuracy")
        lines.append("")
        lines.append(f"Scene-level accuracy = correct scenes / total scenes = {correct}/{total} = {100 * correct / total:.1f}%")
        lines.append("")
        lines.append(f"Frame-level accuracy = correct frames / total frames = {frame_correct}/{frame_total} = "
                     f"{100 * frame_correct / frame_total:.1f}%")
        lines.append("")
        lines.append("| | Predicted Person | Predicted No person |")
        lines.append("|---|---|---|")
        lines.append(f"| Actual Person | TP = {tp} | FN = {fn} |")
        lines.append(f"| Actual No person | FP = {fp} | TN = {tn} |")
        lines.append("")
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rec = tp / (tp + fn) if (tp + fn) else float("nan")
        lines.append(f"Precision = TP / (TP + FP) = {prec:.3f}")
        lines.append("")
        lines.append(f"Recall = TP / (TP + FN) = {rec:.3f}")
        lines.append("")

        lines.append("## Candidates for failure analysis")
        lines.append("")
        wrong = [o for o in observations if not o["correct"]]
        if wrong:
            lines.append("Misclassified scenes:")
            lines.append("")
            for o in wrong:
                lines.append(f"- {o['scene']} (ground truth {o['ground_truth']}, decision {o['decision']}, "
                             f"mean score {o['mean_score']:.3f})")
            lines.append("")
        close = sorted(observations, key=lambda o: abs(o["mean_score"] - threshold))[:3]
        lines.append("Scenes closest to the threshold (least confident):")
        lines.append("")
        for o in close:
            lines.append(f"- {o['scene']} (mean score {o['mean_score']:.3f}, "
                         f"{o['frames_person']}/{o['frames_total']} frames detected as person)")
        lines.append("")
        lines.append("Snapshots of each scene (camera view and the 96 x 96 input) are in the snapshots folder.")
        lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Laptop camera to ESP32 Visual Wake Words person detection")
    ap.add_argument("--port", default=None, help="ESP32 serial port, detected automatically if omitted")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--camera", default="0", help="camera index or a video file path")
    ap.add_argument("--frames-per-scene", type=int, default=5)
    ap.add_argument("--scenes", default=os.path.join(SCRIPT_DIR, "scenes.csv"))
    ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "results"))
    args = ap.parse_args()

    scenes = load_scenes(args.scenes)
    run_dir = os.path.join(args.out, datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    snap_dir = os.path.join(run_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)

    port = args.port or find_esp32_port()
    log(f"Using serial port {port} at {args.baud} baud")
    link = ESP32Link(port, args.baud)
    if not link.wait_ready():
        link.close()
        sys.exit(1)
    threshold = float(link.info.get("threshold", "0.5"))

    with open(os.path.join(run_dir, "resource_usage.txt"), "w") as f:
        f.write("\n".join(link.info_lines) + "\n")

    cam_src = int(args.camera) if args.camera.isdigit() else args.camera
    if isinstance(cam_src, int) and platform.system() == "Darwin":
        cap = cv2.VideoCapture(cam_src, cv2.CAP_AVFOUNDATION)
    elif isinstance(cam_src, int) and platform.system() == "Windows":
        cap = cv2.VideoCapture(cam_src, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(cam_src)
    if isinstance(cam_src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        log("Could not open the camera. On macOS, allow camera access for Terminal in "
            "System Settings > Privacy & Security > Camera, then run again.")
        link.close()
        sys.exit(1)

    frame_log = open(os.path.join(run_dir, "frames_log.csv"), "w", newline="")
    fw = csv.writer(frame_log)
    fw.writerow(["time", "person_score", "no_person_score", "decision", "inference_ms",
                 "receive_ms", "round_trip_ms", "scene_recording"])

    infer_ms, receive_ms, rtt_ms, fps_values = [], [], [], []
    observations = []
    scene_idx = 0
    recording = None
    last_t = time.perf_counter()
    window = "Lab 9 - ESP32 Visual Wake Words"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    log("Running. Keys: SPACE record scene, S skip scene, B undo, Q quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log("Camera returned no frame, stopping.")
                break

            img96, crop_box = preprocess(frame)
            t0 = time.perf_counter()
            res = link.infer(img96)
            t1 = time.perf_counter()

            if res is not None:
                rtt = (t1 - t0) * 1000.0
                infer_ms.append(res["invoke_ms"])
                receive_ms.append(res["receive_ms"])
                rtt_ms.append(rtt)
                now = time.perf_counter()
                fps_values.append(1.0 / max(1e-6, now - last_t))
                last_t = now
                fw.writerow([f"{time.time():.3f}", f"{res['person']:.4f}", f"{res['no_person']:.4f}",
                             res["decision"], f"{res['invoke_ms']:.1f}", f"{res['receive_ms']:.1f}",
                             f"{rtt:.1f}", scenes[scene_idx][0] if recording is not None else ""])

                if recording is not None:
                    recording["scores"].append(res["person"])
                    recording["decisions"].append(res["decision"])
                    recording["infer"].append(res["invoke_ms"])
                    if recording["first_frame"] is None:
                        recording["first_frame"] = (frame.copy(), img96.copy())
                    if len(recording["scores"]) >= args.frames_per_scene:
                        scene, gt = scenes[scene_idx]
                        n_person = sum(d == "Person" for d in recording["decisions"])
                        n_total = len(recording["decisions"])
                        decision = "Person" if n_person * 2 > n_total else "No person"
                        obs = {
                            "scene": scene,
                            "ground_truth": gt,
                            "mean_score": statistics.mean(recording["scores"]),
                            "min_score": min(recording["scores"]),
                            "max_score": max(recording["scores"]),
                            "frames_person": n_person,
                            "frames_total": n_total,
                            "frames_correct": sum(d == gt for d in recording["decisions"]),
                            "decision": decision,
                            "correct": decision == gt,
                            "mean_infer": statistics.mean(recording["infer"]),
                            "scene_idx": scene_idx,
                        }
                        observations.append(obs)
                        num = len(observations)
                        cam_img, in_img = recording["first_frame"]
                        cv2.imwrite(os.path.join(snap_dir, f"scene_{num:02d}_camera.jpg"), cam_img)
                        cv2.imwrite(os.path.join(snap_dir, f"scene_{num:02d}_input96.png"),
                                    cv2.resize(in_img, (192, 192), interpolation=cv2.INTER_NEAREST))
                        write_observations(os.path.join(run_dir, "observations.csv"), observations)
                        log(f"Recorded scene {num}: {scene} | truth {gt} | decision {decision} | "
                            f"mean score {obs['mean_score']:.3f} | {'correct' if obs['correct'] else 'WRONG'}")
                        recording = None
                        scene_idx += 1
                        if scene_idx >= len(scenes):
                            log("All scenes recorded. Press Q to finish and write results.")

            if scene_idx < len(scenes):
                scene_text = f"Scene {scene_idx + 1}/{len(scenes)}: {scenes[scene_idx][0]}  [truth: {scenes[scene_idx][1]}]"
            else:
                scene_text = "All scenes recorded. Press Q to finish."
            if recording is not None:
                rec_text = f"RECORDING {len(recording['scores'])}/{args.frames_per_scene} frames, hold still"
            else:
                rec_text = f"SPACE record | S skip | B undo | Q quit   recorded: {len(observations)}"
            stats = ""
            if fps_values:
                stats = (f"round trip {rtt_ms[-1]:.0f} ms  |  {statistics.mean(fps_values[-10:]):.1f} FPS  |  "
                         f"arena used {link.info.get('arena_used', '?')} B")

            cv2.imshow(window, draw_overlay(frame, crop_box, img96, res, stats, scene_text, rec_text, threshold))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" ") and recording is None and scene_idx < len(scenes):
                recording = {"scores": [], "decisions": [], "infer": [], "first_frame": None}
                log(f"Recording scene {scene_idx + 1}: {scenes[scene_idx][0]}")
            elif key in (ord("s"), ord("S")) and recording is None and scene_idx < len(scenes):
                log(f"Skipped scene {scene_idx + 1}: {scenes[scene_idx][0]}")
                scene_idx += 1
            elif key in (ord("b"), ord("B")) and recording is None and observations:
                removed = observations.pop()
                scene_idx = removed["scene_idx"]
                write_observations(os.path.join(run_dir, "observations.csv"), observations)
                log(f"Removed last recorded scene: {removed['scene']}")
    finally:
        frame_log.close()
        cap.release()
        cv2.destroyAllWindows()
        link.close()

    write_observations(os.path.join(run_dir, "observations.csv"), observations)
    write_results(os.path.join(run_dir, "results.md"), link.info, observations, infer_ms, receive_ms,
                  rtt_ms, fps_values, threshold, args.frames_per_scene)
    s = summarize(infer_ms)
    if s:
        log(f"Mean ESP32 inference time: {s['mean']:.1f} ms over {len(infer_ms)} frames")
    if observations:
        correct = sum(o["correct"] for o in observations)
        log(f"Scene accuracy: {correct}/{len(observations)} = {100 * correct / len(observations):.1f}%")
    log(f"Results written to {run_dir}")


if __name__ == "__main__":
    main()
