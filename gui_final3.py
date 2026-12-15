import sys
import cv2
import torch
import numpy as np
import onnxruntime as ort

from datetime import datetime
from collections import deque

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QFileDialog, QTextEdit, QProgressBar,
    QHBoxLayout, QVBoxLayout
)

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QPixmap

import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

SEQ_LEN = 8
FEATURE_DIM = 1280

TEMPERATURE = 1.8
THRESHOLD = 0.52

VOTE_WINDOW = 20
VOTE_RATIO = 0.50

STARTUP_FRAMES = 45

YOLO_CONF = 0.25

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ONNX_PROVIDERS = ["CPUExecutionProvider"]


FRAME_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def scaled_prob(logit: float, temp: float) -> float:

    return 1.0 / (
        1.0 + np.exp(-logit / temp)
    )


def apply_background_blur(frame_rgb, person_boxes, blur_strength=51):

    """
    Background blur disabled to preserve original video clarity.
    """

    return frame_rgb.copy()


# ============================================================
# PERSON TRACKER
# ============================================================

class PersonTracker:

    def __init__(self):

        self.tracks = {}
        self.last_boxes = {}
        self.last_centers = {}

        self.pred_hist = {}
        self.frame_counters = {}

        self.last_suspicious_time = {}

        self.next_id = 0

    def _iou(self, a, b):

        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)

        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

        if inter == 0:
            return 0.0

        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)

        return inter / (area_a + area_b - inter)

    def update(self, boxes, features):

        assigned = {}
        used_ids = set()

        for box, feat in zip(boxes, features):

            best_id = None
            best_iou = 0.3

            for tid, last_box in self.last_boxes.items():

                if tid in used_ids:
                    continue

                iou = self._iou(box, last_box)

                if iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is None:

                best_id = self.next_id
                self.next_id += 1

                self.tracks[best_id] = deque(maxlen=SEQ_LEN)

                self.pred_hist[best_id] = deque(
                    maxlen=VOTE_WINDOW
                )

                self.frame_counters[best_id] = 0

            self.tracks[best_id].append(feat)

            self.frame_counters[best_id] += 1

            assigned[best_id] = box
            self.last_boxes[best_id] = box

            used_ids.add(best_id)

        for tid in list(self.tracks.keys()):

            if tid not in assigned:

                self.tracks.pop(tid, None)
                self.last_boxes.pop(tid, None)
                self.frame_counters.pop(tid, None)
                self.last_centers.pop(tid, None)
                self.pred_hist.pop(tid, None)
                self.last_suspicious_time.pop(tid, None)

        return assigned

    def vote_suspicious(self, tid, prob):

        if self.frame_counters.get(tid, 0) < STARTUP_FRAMES:
            return False

        self.pred_hist[tid].append(prob)

        history = self.pred_hist[tid]

        if len(history) < 10:
            return False

        susp_votes = sum(
            1 for p in history if p >= THRESHOLD
        )

        is_now_susp = (
            susp_votes / len(history)
        ) >= VOTE_RATIO

        if is_now_susp:

            self.last_suspicious_time[tid] = datetime.now()

            return True

        if tid in self.last_suspicious_time:

            elapsed = (
                datetime.now() -
                self.last_suspicious_time[tid]
            ).total_seconds()

            if elapsed < 1.5:
                return True

        return False


# ============================================================
# INFERENCE WORKER
# ============================================================

class InferenceWorker(QThread):

    frame_ready = pyqtSignal(np.ndarray, list)
    error_signal = pyqtSignal(str)

    def __init__(self, source, yolo_model, cnn_model, onnx_session):

        super().__init__()

        self.source = source

        self.yolo = yolo_model
        self.cnn = cnn_model

        self.lstm = onnx_session

        self.input_name = self.lstm.get_inputs()[0].name
        self.output_name = self.lstm.get_outputs()[0].name

        self._running = True

        self.tracker = PersonTracker()

    def stop(self):

        self._running = False

    def run(self):

        cap = cv2.VideoCapture(self.source)

        try:

            if not cap.isOpened():

                raise RuntimeError(
                    "Unable to open selected video."
                )

            while self._running:

                ret, frame = cap.read()

                if not ret:
                    break

                frame_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # ----------------------------------------
                # YOLO PERSON DETECTION
                # ----------------------------------------

                results = self.yolo(
                    frame_rgb,
                    classes=[0],
                    verbose=False,
                    conf=YOLO_CONF
                )

                person_boxes = []

                if results[0].boxes is not None:

                    h, w = frame_rgb.shape[:2]

                    for box in results[0].boxes.xyxy:

                        x1, y1, x2, y2 = (
                            box.cpu().numpy().astype(int)
                        )

                        person_boxes.append((
                            max(0, x1),
                            max(0, y1),
                            min(w, x2),
                            min(h, y2)
                        ))

                # ----------------------------------------
                # MOBILENETV2 FEATURE EXTRACTION
                # ----------------------------------------

                features = []
                valid_boxes = []

                for (x1, y1, x2, y2) in person_boxes:

                    crop = frame_rgb[y1:y2, x1:x2]

                    if crop.size == 0:
                        continue

                    tensor = FRAME_TRANSFORM(
                        crop
                    ).unsqueeze(0).to(DEVICE)

                    with torch.no_grad():

                        feat = self.cnn(
                            tensor
                        ).cpu().numpy()[0]

                    features.append(feat)

                    valid_boxes.append(
                        (x1, y1, x2, y2)
                    )

                # ----------------------------------------
                # PERSON TRACKING
                # ----------------------------------------

                assigned_boxes = self.tracker.update(
                    valid_boxes,
                    features
                )

                person_results = []

                # ----------------------------------------
                # ONNX LSTM INFERENCE
                # ----------------------------------------

                for tid, box in assigned_boxes.items():

                    feat_deque = self.tracker.tracks[tid]

                    prob = 0.0
                    is_susp = False

                    if len(feat_deque) == SEQ_LEN:

                        seq = np.stack(
                            list(feat_deque)
                        ).astype(np.float32)

                        seq = np.expand_dims(
                            seq,
                            axis=0
                        )

                        # ONNX Runtime inference

                        outputs = self.lstm.run(
                            [self.output_name],
                            {
                                self.input_name: seq
                            }
                        )

                        raw_logit = float(
                            outputs[0].item()
                        )

                        prob = scaled_prob(
                            raw_logit,
                            TEMPERATURE
                        )

                        is_susp = (
                            self.tracker.vote_suspicious(
                                tid,
                                prob
                            )
                        )

                    person_results.append(
                        (box, prob, is_susp)
                    )

                # ----------------------------------------
                # DISPLAY
                # ----------------------------------------

                display = apply_background_blur(
                    frame_rgb,
                    valid_boxes
                )

                for (x1, y1, x2, y2), prob, is_susp in person_results:

                    color = (
                        (220, 50, 50)
                        if is_susp
                        else (50, 210, 100)
                    )

                    cv2.rectangle(
                        display,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    label = (
                        f"SUSPICIOUS {int(prob * 100)}%"
                        if is_susp
                        else "Normal"
                    )

                    cv2.putText(
                        display,
                        label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

                self.frame_ready.emit(
                    display,
                    person_results
                )

        except Exception as e:

            self.error_signal.emit(str(e))

        finally:

            cap.release()


# ============================================================
# MAIN GUI
# ============================================================

class MainWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "SAD-mart | Final Project Presentation"
        )

        self.setMinimumSize(1100, 750)

        self.worker = None

        self.yolo = None
        self.cnn = None
        self.lstm = None

        self.selected_video = None

        self.preview_cap = None

        self.preview_timer = QTimer(self)

        self.preview_timer.timeout.connect(
            self._preview_frame
        )

        self._build_ui()
        self._apply_style()

    # --------------------------------------------------------
    # UI
    # --------------------------------------------------------

    def _build_ui(self):

        central = QWidget()

        self.setCentralWidget(central)

        root = QVBoxLayout(central)

        self.alert_banner = QLabel("● SYSTEM IDLE")

        self.alert_banner.setAlignment(Qt.AlignCenter)

        self.alert_banner.setFixedHeight(45)

        self.alert_banner.setStyleSheet(
            "background: #2c3e50; color: white; "
            "font-weight: bold; font-size: 16px;"
        )

        root.addWidget(self.alert_banner)

        mid = QHBoxLayout()

        self.video_label = QLabel(
            "Load a Video to Begin"
        )

        self.video_label.setAlignment(Qt.AlignCenter)

        self.video_label.setStyleSheet(
            "background:#000; border-radius:8px;"
        )

        mid.addWidget(
            self.video_label,
            stretch=3
        )

        sidebar = QVBoxLayout()

        self.log_box = QTextEdit()

        self.log_box.setReadOnly(True)

        sidebar.addWidget(
            QLabel("Real-time Log:")
        )

        sidebar.addWidget(self.log_box)

        self.conf_bar = QProgressBar()

        sidebar.addWidget(
            QLabel("Max Suspicion Level:")
        )

        sidebar.addWidget(self.conf_bar)

        mid.addLayout(
            sidebar,
            stretch=1
        )

        root.addLayout(mid)

        # Controls

        ctrl = QHBoxLayout()

        self.btn_model = QPushButton(
            "1. Load ONNX Model"
        )

        self.btn_load_video = QPushButton(
            "2. Load Video"
        )

        self.btn_video = QPushButton(
            "3. Start Surveillance"
        )

        self.btn_stop = QPushButton(
            "Stop"
        )

        ctrl.addWidget(self.btn_model)
        ctrl.addWidget(self.btn_load_video)
        ctrl.addWidget(self.btn_video)
        ctrl.addWidget(self.btn_stop)

        root.addLayout(ctrl)

        # Button connections

        self.btn_model.clicked.connect(
            self._load_model
        )

        self.btn_load_video.clicked.connect(
            self._load_video
        )

        self.btn_video.clicked.connect(
            self._start_surveillance
        )

        self.btn_stop.clicked.connect(
            self._stop
        )

    # --------------------------------------------------------
    # STYLE
    # --------------------------------------------------------

    def _apply_style(self):

        self.setStyleSheet("""
            QMainWindow {
                background:#12121f;
            }

            QLabel {
                color:#eee;
                font-family: sans-serif;
            }

            QPushButton {
                background:#1c1c35;
                color:#eee;
                padding:10px;
                border-radius:5px;
                font-weight: bold;
            }

            QPushButton:hover {
                background:#303052;
            }

            QTextEdit {
                background: #0a0a14;
                color: #00ff00;
                font-family: 'Consolas';
            }
        """)

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    def _load_model(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select ONNX Model",
            "models",
            "ONNX Model (*.onnx)"
        )

        if not path:
            return

        try:

            self.log_box.append(
                "Loading SAD-mart models..."
            )

            # ----------------------------------------
            # LOAD ONNX LSTM
            # ----------------------------------------

            lstm = ort.InferenceSession(
                path,
                providers=ONNX_PROVIDERS
            )

            # ----------------------------------------
            # LOAD MOBILENETV2
            # ----------------------------------------

            backbone = models.mobilenet_v2(
                weights=models.MobileNet_V2_Weights.DEFAULT
            )

            cnn = nn.Sequential(
                *list(backbone.children())[:-1],
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten()
            ).to(DEVICE)

            cnn.eval()

            # ----------------------------------------
            # LOAD YOLO
            # ----------------------------------------

            yolo = YOLO("yolov8s.pt")

            # Assign only after successful loading

            self.lstm = lstm
            self.cnn = cnn
            self.yolo = yolo

            self.log_box.append(
                "ONNX Runtime: CPUExecutionProvider"
            )

            self.log_box.append(
                "MobileNetV2: LOADED"
            )

            self.log_box.append(
                "YOLOv8s: LOADED"
            )

            self.log_box.append(
                "SAD-mart Core: SYNCED"
            )

            self.alert_banner.setText(
                "STATUS: MODEL READY"
            )

        except Exception as e:

            self.log_box.append(
                f"Model loading error: {e}"
            )

            self.alert_banner.setText(
                "STATUS: MODEL LOADING ERROR"
            )

    # --------------------------------------------------------
    # LOAD VIDEO AND PREVIEW
    # --------------------------------------------------------

    def _load_video(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )

        if not path:
            return

        self._stop()

        cap = cv2.VideoCapture(path)

        if not cap.isOpened():

            cap.release()

            self.log_box.append(
                "Error: Unable to open selected video."
            )

            return

        self.preview_cap = cap
        self.selected_video = path

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25

        interval = max(
            1,
            int(1000 / fps)
        )

        self.preview_timer.start(interval)

        self.log_box.append(
            f"Video loaded: {path}"
        )

        self.alert_banner.setText(
            "STATUS: VIDEO PREVIEW"
        )

    # --------------------------------------------------------
    # PREVIEW FRAME
    # --------------------------------------------------------

    def _preview_frame(self):

        if self.preview_cap is None:
            return

        ret, frame = self.preview_cap.read()

        if not ret:

            self.preview_timer.stop()

            self.preview_cap.release()

            self.preview_cap = None

            self.log_box.append(
                "Video preview completed."
            )

            self.alert_banner.setText(
                "STATUS: PREVIEW COMPLETED"
            )

            return

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        self._display_frame(frame_rgb)

    # --------------------------------------------------------
    # START AI SURVEILLANCE
    # --------------------------------------------------------

    def _start_surveillance(self):

        if not self.selected_video:

            self.log_box.append(
                "Please load a video first."
            )

            return

        if not all([
            self.lstm,
            self.cnn,
            self.yolo
        ]):

            self.log_box.append(
                "Please load ONNX model first."
            )

            return

        self._stop()

        self.worker = InferenceWorker(
            self.selected_video,
            self.yolo,
            self.cnn,
            self.lstm
        )

        self.worker.frame_ready.connect(
            self._on_frame
        )

        self.worker.error_signal.connect(
            self._on_worker_error
        )

        self.worker.start()

        self.log_box.append(
            "AI surveillance started."
        )

        self.alert_banner.setText(
            "STATUS: SURVEILLANCE ACTIVE"
        )

    # --------------------------------------------------------
    # DISPLAY FRAME
    # --------------------------------------------------------

    def _display_frame(self, frame):

        h, w, ch = frame.shape

        qt_img = QImage(
            frame.data,
            w,
            h,
            ch * w,
            QImage.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(qt_img)

        self.video_label.setPixmap(
            pixmap.scaled(
                self.video_label.width(),
                self.video_label.height(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    # --------------------------------------------------------
    # AI FRAME CALLBACK
    # --------------------------------------------------------

    def _on_frame(self, frame, results):

        self._display_frame(frame)

        max_prob = max(
            [p for _, p, _ in results] + [0]
        )

        n_susp = sum(
            1 for _, _, s in results if s
        )

        self.conf_bar.setValue(
            int(max_prob * 100)
        )

        if n_susp > 0:

            self.alert_banner.setText(
                f"ALERT: {n_susp} SUSPICIOUS ENTITY"
            )

            self.alert_banner.setStyleSheet(
                "background: #c0392b; color: white; "
                "font-weight: bold;"
            )

        else:

            self.alert_banner.setText(
                "STATUS: ALL CLEAR"
            )

            self.alert_banner.setStyleSheet(
                "background: #27ae60; color: white; "
                "font-weight: bold;"
            )

    # --------------------------------------------------------
    # WORKER ERROR
    # --------------------------------------------------------

    def _on_worker_error(self, message):

        self.log_box.append(
            f"Surveillance error: {message}"
        )

        self.alert_banner.setText(
            "STATUS: SURVEILLANCE ERROR"
        )

    # --------------------------------------------------------
    # STOP
    # --------------------------------------------------------

    def _stop(self):

        self.preview_timer.stop()

        if self.preview_cap is not None:

            self.preview_cap.release()

            self.preview_cap = None

        if self.worker is not None:

            self.worker.stop()

            self.worker.wait()

            self.worker = None

        self.log_box.append(
            "Playback / surveillance stopped."
        )

        self.alert_banner.setText(
            "● SYSTEM IDLE"
        )

        self.alert_banner.setStyleSheet(
            "background: #2c3e50; color: white; "
            "font-weight: bold;"
        )

    # --------------------------------------------------------
    # WINDOW CLOSE
    # --------------------------------------------------------

    def closeEvent(self, event):

        self._stop()

        event.accept()


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    win = MainWindow()

    win.show()

    sys.exit(app.exec_())