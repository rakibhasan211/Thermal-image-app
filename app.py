# Thermal Detection Camera App (Python + OpenCV)
# Features:
# - Live view from default camera (or simulated thermal if none detected)
# - Color palettes: JET, TURBO, INFERNO
# - Spot temperature at mouse click
# - ROI selection with min/max/avg temperature
# - Adjustable emissivity
# - Snapshot (Space) and basic video recording (v)
# - Threshold alert (a) for high temperature
#
# Notes:
# - Temperature is simulated from 20C to 80C based on pixel intensity when
#   using non-radiometric sources. Replace mapping with vendor SDK for real data.

import cv2
import numpy as np
import time
import os
import csv
import argparse
import glob
from collections import deque
try:
    import winsound
except Exception:
    winsound = None


class ThermalCamera:
    def __init__(self, cam_index: int = 0, width: int = 640, height: int = 480):
        self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        self.width = width
        self.height = height
        self.simulated = False
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        else:
            self.simulated = True
            self.t = 0.0

    def get_counts(self) -> np.ndarray:
        if not self.simulated:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                self.simulated = True
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                return gray
        # Simulated thermal counts: gradient + a hot spot moving
        self.t += 0.05
        x = np.linspace(0, 1, self.width)
        y = np.linspace(0, 1, self.height)
        xv, yv = np.meshgrid(x, y)
        base = (xv + yv) * 127
        cx = int((np.sin(self.t) * 0.4 + 0.5) * self.width)
        cy = int((np.cos(self.t * 0.7) * 0.4 + 0.5) * self.height)
        hot = np.zeros_like(base)
        cv2.circle(hot, (cx, cy), int(min(self.width, self.height) * 0.1), 255, -1)
        counts = np.clip(base + hot * 0.6, 0, 255).astype(np.uint8)
        return counts

    def release(self):
        if self.cap is not None:
            self.cap.release()


class RadiometricFileSource:
    def __init__(self, folder: str, width: int = 640, height: int = 480):
        self.files = sorted(glob.glob(os.path.join(folder, '*.png')) + glob.glob(os.path.join(folder, '*.tif')))
        self.idx = 0
        self.width = width
        self.height = height
        if len(self.files) == 0:
            self.simulated = True
            self.t = 0.0
        else:
            self.simulated = False

    def get_counts(self) -> np.ndarray:
        if not self.simulated and len(self.files) > 0:
            path = self.files[self.idx]
            self.idx = (self.idx + 1) % len(self.files)
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                self.simulated = True
            else:
                if len(img.shape) == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if img.dtype != np.uint16:
                    img = cv2.normalize(img, None, 0, 65535, cv2.NORM_MINMAX).astype(np.uint16)
                if (img.shape[1] != self.width) or (img.shape[0] != self.height):
                    img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
                return img
        # fallback to simulated
        self.t += 0.05
        x = np.linspace(0, 1, self.width)
        y = np.linspace(0, 1, self.height)
        xv, yv = np.meshgrid(x, y)
        base = (xv + yv) * 32767.0
        cx = int((np.sin(self.t) * 0.4 + 0.5) * self.width)
        cy = int((np.cos(self.t * 0.7) * 0.4 + 0.5) * self.height)
        hot = np.zeros_like(base)
        cv2.circle(hot, (cx, cy), int(min(self.width, self.height) * 0.1), 65535, -1)
        counts = np.clip(base + hot * 0.6, 0, 65535).astype(np.uint16)
        return counts


class ThermalProcessor:
    def __init__(self, min_temp_c: float = 20.0, max_temp_c: float = 80.0, emissivity: float = 0.95):
        self.min_temp_c = min_temp_c
        self.max_temp_c = max_temp_c
        self.emissivity = emissivity

    def counts_to_temp(self, counts: np.ndarray) -> np.ndarray:
        c = counts.astype(np.float32)
        if counts.dtype == np.uint8:
            norm = c / 255.0
        elif counts.dtype == np.uint16:
            norm = c / 65535.0
        else:
            cmin, cmax = float(np.min(c)), float(np.max(c))
            denom = max(1e-6, cmax - cmin)
            norm = (c - cmin) / denom
        temp = self.min_temp_c + norm * (self.max_temp_c - self.min_temp_c)
        return temp * self.emissivity

    def pixel_temp(self, counts: np.ndarray, x: int, y: int) -> float:
        x = int(np.clip(x, 0, counts.shape[1] - 1))
        y = int(np.clip(y, 0, counts.shape[0] - 1))
        val = float(counts[y, x])
        if counts.dtype == np.uint8:
            norm = val / 255.0
        elif counts.dtype == np.uint16:
            norm = val / 65535.0
        else:
            cmin, cmax = float(np.min(counts)), float(np.max(counts))
            denom = max(1e-6, cmax - cmin)
            norm = (val - cmin) / denom
        return float(self.min_temp_c + norm * (self.max_temp_c - self.min_temp_c)) * self.emissivity


class PaletteMapper:
    PALETTES = ["JET", "TURBO", "INFERNO", "IRONBOW"]

    def __init__(self):
        self.idx = 0
        self._ironbow = self._make_ironbow_lut()

    def name(self) -> str:
        return self.PALETTES[self.idx]

    def next(self):
        self.idx = (self.idx + 1) % len(self.PALETTES)

    def _make_ironbow_lut(self) -> np.ndarray:
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        stops = [
            (0,   (0,   0,   0)),      # black
            (64,  (128, 0,   128)),    # purple
            (128, (0,   0,   255)),    # red
            (192, (0,   165, 255)),    # orange
            (224, (0,   255, 255)),    # yellow
            (255, (255, 255, 255)),    # white
        ]
        for i in range(len(stops) - 1):
            a_idx, a_col = stops[i]
            b_idx, b_col = stops[i + 1]
            span = max(1, b_idx - a_idx)
            for j in range(a_idx, b_idx + 1):
                t = (j - a_idx) / span
                lut[j, 0, 0] = int(a_col[0] + t * (b_col[0] - a_col[0]))
                lut[j, 0, 1] = int(a_col[1] + t * (b_col[1] - a_col[1]))
                lut[j, 0, 2] = int(a_col[2] + t * (b_col[2] - a_col[2]))
        return lut

    def apply(self, counts: np.ndarray) -> np.ndarray:
        # Ensure 8-bit
        img8 = counts
        if img8.dtype != np.uint8:
            img8 = cv2.normalize(counts, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        name = self.name()
        if name == "JET":
            return cv2.applyColorMap(img8, cv2.COLORMAP_JET)
        elif name == "TURBO":
            # TURBO available in newer OpenCV; fallback to HOT
            try:
                return cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
            except Exception:
                return cv2.applyColorMap(img8, cv2.COLORMAP_HOT)
        elif name == "INFERNO":
            try:
                return cv2.applyColorMap(img8, cv2.COLORMAP_INFERNO)
            except Exception:
                return cv2.applyColorMap(img8, cv2.COLORMAP_HOT)
        elif name == "IRONBOW":
            return cv2.applyColorMap(img8, self._ironbow)
        return cv2.applyColorMap(img8, cv2.COLORMAP_JET)


class ROISelector:
    def __init__(self):
        self.dragging = False
        self.start = None
        self.end = None
        self.roi = None  # (x1, y1, x2, y2)

    def reset(self):
        self.dragging = False
        self.start = None
        self.end = None
        self.roi = None

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.start = (x, y)
            self.end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False
            self.end = (x, y)
            x1, y1 = self.start
            x2, y2 = self.end
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            self.roi = (x1, y1, x2, y2)

    def draw(self, img: np.ndarray):
        if self.dragging and self.start and self.end:
            cv2.rectangle(img, self.start, self.end, (0, 255, 255), 1)
        if self.roi:
            x1, y1, x2, y2 = self.roi
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    def stats(self, counts: np.ndarray):
        if not self.roi:
            return None
        x1, y1, x2, y2 = self.roi
        x1 = max(0, min(x1, counts.shape[1] - 1))
        x2 = max(0, min(x2, counts.shape[1]))
        y1 = max(0, min(y1, counts.shape[0] - 1))
        y2 = max(0, min(y2, counts.shape[0]))
        if x2 <= x1 or y2 <= y1:
            return None
        roi = counts[y1:y2, x1:x2]
        return roi


class Recorder:
    def __init__(self):
        self.writer = None
        self.enabled = False
        self.path = None
        self.fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.buffer = deque(maxlen=300)

    def toggle(self, frame_shape):
        if self.enabled:
            self.stop()
        else:
            h, w = frame_shape[:2]
            ts = time.strftime("%Y%m%d_%H%M%S")
            os.makedirs("recordings", exist_ok=True)
            self.path = os.path.join("recordings", f"thermal_{ts}.mp4")
            self.writer = cv2.VideoWriter(self.path, self.fourcc, 20.0, (w, h))
            self.enabled = True

    def write(self, frame):
        if self.enabled and self.writer is not None:
            self.writer.write(frame)

    def stop(self):
        if self.writer is not None:
            self.writer.release()
        self.writer = None
        self.enabled = False
        self.path = None


class Logger:
    def __init__(self, interval_sec: float = 1.0):
        self.enabled = False
        self.path = None
        self.interval_sec = interval_sec
        self._last_write = 0.0
        self._writer = None
        self._csv = None

    def toggle(self):
        if self.enabled:
            self.stop()
        else:
            ts = time.strftime("%Y%m%d_%H%M%S")
            os.makedirs("logs", exist_ok=True)
            self.path = os.path.join("logs", f"thermal_log_{ts}.csv")
            self._writer = open(self.path, "w", newline="")
            self._csv = csv.writer(self._writer)
            self._csv.writerow(["time","spot_x","spot_y","spot_temp_c","roi_min_c","roi_max_c","roi_avg_c","frame_max_c"])
            self.enabled = True

    def maybe_write(self, spot, spot_temp_c, roi_stats, frame_max_c):
        if not self.enabled or self._writer is None:
            return
        now = time.time()
        if now - self._last_write >= self.interval_sec:
            sx = spot[0] if spot else ""
            sy = spot[1] if spot else ""
            st = f"{spot_temp_c:.2f}" if (spot is not None and spot_temp_c is not None) else ""
            if roi_stats is not None:
                t_min, t_max, t_mean = roi_stats
            else:
                t_min = t_max = t_mean = ""
            self._csv.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), sx, sy, st, t_min, t_max, t_mean, frame_max_c])
            self._last_write = now

    def stop(self):
        if self._writer is not None:
            self._writer.close()
        self._writer = None
        self._csv = None
        self.enabled = False
        self.path = None


class AlertManager:
    def __init__(self, cooldown_sec: float = 2.0):
        self.threshold_c = None
        self.cooldown_sec = cooldown_sec
        self._last_fire = 0.0

    def set_threshold(self, value_c: float):
        self.threshold_c = value_c

    def check(self, frame_max_c: float) -> bool:
        if self.threshold_c is None:
            return False
        now = time.time()
        if frame_max_c >= self.threshold_c and (now - self._last_fire) >= self.cooldown_sec:
            self._last_fire = now
            if 'winsound' in globals() and winsound is not None:
                try:
                    winsound.Beep(1000, 200)
                except Exception:
                    pass
            return True
        return False


def overlay_text(img, lines, org=(10, 20)):
    x, y = org
    for line in lines:
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        y += 18


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, default=None, help="Folder of radiometric images (PNG/TIF) to play as source")
    args = parser.parse_args()

    cam = RadiometricFileSource(args.folder) if args.folder else ThermalCamera()
    proc = ThermalProcessor()
    pal = PaletteMapper()
    roi = ROISelector()
    rec = Recorder()
    log = Logger()
    alert = AlertManager()

    window_name = "ThermalCam"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, roi.on_mouse)

    spot = None  # (x, y)

    while True:
        counts = cam.get_counts()
        colored = pal.apply(counts)

        # Spot temperature display
        spot_line = ""
        spot_temp_c = None
        if spot:
            x, y = spot
            spot_temp_c = proc.pixel_temp(counts, x, y)
            cv2.circle(colored, (x, y), 4, (0, 255, 255), -1)
            spot_line = f"Spot: ({x},{y}) {spot_temp_c:.1f}C"

        # ROI visualization and stats
        roi.draw(colored)
        stats_line = ""
        roi_counts = roi.stats(counts)
        roi_stats = None
        if roi_counts is not None:
            roi_temps = proc.counts_to_temp(roi_counts)
            t_min = float(np.min(roi_temps))
            t_max = float(np.max(roi_temps))
            t_mean = float(np.mean(roi_temps))
            roi_stats = (t_min, t_max, t_mean)
            stats_line = f"ROI: min {t_min:.1f}C, max {t_max:.1f}C, avg {t_mean:.1f}C"

        # Frame max for alert/logging
        temps = proc.counts_to_temp(counts)
        frame_max_c = float(np.max(temps))

        # Alert overlay
        alert_line = ""
        if alert.check(frame_max_c):
            cv2.putText(colored, "ALERT", (10, colored.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        if alert.threshold_c is not None:
            alert_line = f"Alert >= {alert.threshold_c:.1f}C"

        # Recording
        rec.write(colored)

        # Logging
        log.maybe_write(spot, spot_temp_c, roi_stats, frame_max_c)

        # HUD
        lines = [
            f"Palette: {pal.name()}",
            f"Emissivity: {proc.emissivity:.2f}",
            f"Scale: {proc.min_temp_c:.1f}–{proc.max_temp_c:.1f}C",
            spot_line,
            stats_line,
            alert_line,
            "Keys: p=palette, click=set spot, r-drag=ROI, e/E=emissivity, [ ]=min-,min+, 9/0=max-,max+, a=set alert, l=log, Space=snapshot, v=record, q=quit",
        ]
        overlay_text(colored, [ln for ln in lines if ln])

        cv2.imshow(window_name, colored)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            pal.next()
        elif key == ord('r'):
            roi.reset()
        elif key == ord('v'):
            rec.toggle(colored.shape)
        elif key == ord(' '):
            ts = time.strftime("%Y%m%d_%H%M%S")
            os.makedirs("snapshots", exist_ok=True)
            path = os.path.join("snapshots", f"thermal_{ts}.png")
            cv2.imwrite(path, colored)
        elif key == ord('a'):
            # Set alert threshold to current spot or ROI max, fallback to 60C
            if spot:
                alert.set_threshold(proc.pixel_temp(counts, spot[0], spot[1]))
            elif roi_counts is not None:
                alert.set_threshold(float(np.max(proc.counts_to_temp(roi_counts))))
            else:
                alert.set_threshold(60.0)
        elif key == ord('l'):
            log.toggle()
        elif key == ord('e'):
            proc.emissivity = float(np.clip(proc.emissivity - 0.01, 0.10, 1.00))
        elif key == ord('E'):
            proc.emissivity = float(np.clip(proc.emissivity + 0.01, 0.10, 1.00))
        elif key == ord('['):
            proc.min_temp_c = float(np.clip(proc.min_temp_c - 1.0, -50.0, proc.max_temp_c - 1.0))
        elif key == ord(']'):
            proc.min_temp_c = float(np.clip(proc.min_temp_c + 1.0, -50.0, proc.max_temp_c - 1.0))
        elif key == ord('9'):
            proc.max_temp_c = float(np.clip(proc.max_temp_c - 1.0, proc.min_temp_c + 1.0, 200.0))
        elif key == ord('0'):
            proc.max_temp_c = float(np.clip(proc.max_temp_c + 1.0, proc.min_temp_c + 1.0, 200.0))

        # Update spot position from last mouse position if left button clicked
        # Use ROISelector start/end to infer last click
        if roi.start and not roi.dragging and roi.end == roi.start:
            spot = roi.start

    rec.stop()
    log.stop()
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
