import sys
import cv2
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import deque

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QFileDialog, QTextEdit, QProgressBar,
    QHBoxLayout, QVBoxLayout, QSizePolicy,
)
from PyQt5.QtCore  import Qt, QThread, pyqtSignal
from PyQt5.QtGui   import QImage, QPixmap, QFont

import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO

# ─────────────────────────────────────────────
# CONFIG (RE-CALIBRATED FOR REACTIVITY)
# ─────────────────────────────────────────────
SEQ_LEN         = 8    
FEATURE_DIM     = 1280
HIDDEN_SIZE     = 64
NUM_LAYERS      = 1

# --- Logic Parameters (Optimized for the "Sweet Spot") ---
TEMPERATURE     = 1.8   # Makes the 58% jump to 80%+ during actual theft
THRESHOLD       = 0.52  # Threshold set to catch mid-range suspicious moves
VOTE_WINDOW     = 20    
VOTE_RATIO      = 0.50  
STARTUP_FRAMES  = 45    

YOLO_CONF       = 0.25
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"

FRAME_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def scaled_prob(logit: float, temp: float) -> float:
    return torch.sigmoid(torch.tensor(logit / temp)).item()

def apply_background_blur(frame_rgb, person_boxes, blur_strength=51):
    if blur_strength % 2 == 0: blur_strength += 1
    blurred = cv2.GaussianBlur(frame_rgb, (blur_strength, blur_strength), 0)
    result = blurred.copy()
    h, w = frame_rgb.shape[:2]
    for (x1, y1, x2, y2) in person_boxes:
        pad = 10
        px1, py1 = max(0, x1-pad), max(0, y1-pad)
        px2, py2 = min(w, x2+pad), min(h, y2+pad)
        result[py1:py2, px1:px2] = frame_rgb[py1:py2, px1:px2]
    return result

# ─────────────────────────────────────────────
# TRACKING & VOTING LOGIC (FIXED FOR KEYERROR)
# ─────────────────────────────────────────────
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
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        if inter == 0: return 0.0
        return inter / ((ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter)

    def update(self, boxes, features):
        assigned = {}
        for box, feat in zip(boxes, features):
            best_id, best_iou = None, 0.3
            for tid, last_box in self.last_boxes.items():
                iou = self._iou(box, last_box)
                if iou > best_iou:
                    best_iou, best_id = iou, tid
            
            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
                self.tracks[best_id] = deque(maxlen=SEQ_LEN)
                self.pred_hist[best_id] = deque(maxlen=VOTE_WINDOW)
                self.frame_counters[best_id] = 0
            
            self.tracks[best_id].append(feat)
            self.frame_counters[best_id] += 1
            assigned[best_id] = box
            self.last_boxes[best_id] = box # Save box for future tracking

        # SAFE CLEANUP: Only pop if key exists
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
        if len(history) < 10: return False
        
        susp_votes = sum(1 for p in history if p >= THRESHOLD)
        is_now_susp = (susp_votes / len(history)) >= VOTE_RATIO

        if is_now_susp:
            self.last_suspicious_time[tid] = datetime.now()
            return True
        
        if tid in self.last_suspicious_time:
            if (datetime.now() - self.last_suspicious_time[tid]).total_seconds() < 1.5:
                return True
        return False

# ─────────────────────────────────────────────
# INFERENCE WORKER
# ─────────────────────────────────────────────
class InferenceWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray, list)
    error_signal = pyqtSignal(str)

    def __init__(self, source, yolo_model, cnn_model, lstm_model):
        super().__init__()
        self.source, self.yolo, self.cnn, self.lstm = source, yolo_model, cnn_model, lstm_model
        self._running = True
        self.tracker = PersonTracker()

    def stop(self): self._running = False

    def run(self):
        cap = cv2.VideoCapture(self.source)
        while self._running:
            ret, frame = cap.read()
            if not ret: break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            results = self.yolo(frame_rgb, classes=[0], verbose=False, conf=YOLO_CONF)
            person_boxes = []
            if results[0].boxes is not None:
                h, w = frame_rgb.shape[:2]
                for box in results[0].boxes.xyxy:
                    x1,y1,x2,y2 = box.cpu().numpy().astype(int)
                    person_boxes.append((max(0,x1), max(0,y1), min(w,x2), min(h,y2)))

            features = []
            for (x1,y1,x2,y2) in person_boxes:
                crop = frame_rgb[y1:y2, x1:x2]
                if crop.size == 0: continue
                tensor = FRAME_TRANSFORM(crop).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    feat = self.cnn(tensor).cpu().numpy()[0]
                features.append(feat)

            assigned_boxes = self.tracker.update(person_boxes, features)
            person_results = []

            for tid, box in assigned_boxes.items():
                feat_deque = self.tracker.tracks[tid]
                prob, is_susp = 0.0, False
                if len(feat_deque) == SEQ_LEN:
                    seq = torch.tensor(np.stack(list(feat_deque)), dtype=torch.float32).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        raw_logit = self.lstm(seq).item()
                        prob = scaled_prob(raw_logit, TEMPERATURE)
                        is_susp = self.tracker.vote_suspicious(tid, prob)
                person_results.append((box, prob, is_susp))

            display = apply_background_blur(frame_rgb, person_boxes)
            for (x1,y1,x2,y2), prob, is_susp in person_results:
                color = (220, 50, 50) if is_susp else (50, 210, 100)
                cv2.rectangle(display, (x1,y1), (x2,y2), color, 2)
                label = f"SUSPICIOUS {int(prob*100)}%" if is_susp else "Normal"
                cv2.putText(display, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            self.frame_ready.emit(display, person_results)
        cap.release()

# ─────────────────────────────────────────────
# MAIN UI
# ─────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SAD-mart | Final Project Presentation")
        self.setMinimumSize(1100, 750)
        self.worker = None
        self.yolo, self.cnn, self.lstm = None, None, None
        self._build_ui()
        self._apply_style()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        
        self.alert_banner = QLabel("● SYSTEM IDLE")
        self.alert_banner.setAlignment(Qt.AlignCenter)
        self.alert_banner.setFixedHeight(45)
        self.alert_banner.setStyleSheet("background: #2c3e50; color: white; font-weight: bold; font-size: 16px;")
        root.addWidget(self.alert_banner)

        mid = QHBoxLayout()
        self.video_label = QLabel("Click 'Load Weights' to Begin")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background:#000; border-radius:8px;")
        mid.addWidget(self.video_label, stretch=3)

        sidebar = QVBoxLayout()
        self.log_box = QTextEdit()
        sidebar.addWidget(QLabel("Real-time Log:"))
        sidebar.addWidget(self.log_box)
        
        self.conf_bar = QProgressBar()
        sidebar.addWidget(QLabel("Max Suspicion Level:"))
        sidebar.addWidget(self.conf_bar)
        mid.addLayout(sidebar, stretch=1)
        root.addLayout(mid)

        ctrl = QHBoxLayout()
        self.btn_model = QPushButton("1. Load Weights")
        self.btn_video = QPushButton("2. Start Surveillance")
        self.btn_stop = QPushButton("Stop")
        ctrl.addWidget(self.btn_model)
        ctrl.addWidget(self.btn_video)
        ctrl.addWidget(self.btn_stop)
        root.addLayout(ctrl)

        self.btn_model.clicked.connect(self._load_model)
        self.btn_video.clicked.connect(self._load_video)
        self.btn_stop.clicked.connect(self._stop)

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow { background:#12121f; }
            QLabel { color:#eee; font-family: sans-serif; }
            QPushButton { background:#1c1c35; color:#eee; padding:10px; border-radius:5px; font-weight: bold; }
            QTextEdit { background: #0a0a14; color: #00ff00; font-family: 'Consolas'; }
        """)

    def _load_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select .pth", "", "PyTorch (*.pth)")
        if not path: return
        try:
            from model import SuspiciousActivityLSTM
            self.lstm = SuspiciousActivityLSTM(feature_dim=FEATURE_DIM, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS).to(DEVICE)
            ckpt = torch.load(path, map_location=DEVICE)
            state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            self.lstm.load_state_dict(state_dict)
            self.lstm.eval()
            
            backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            self.cnn = nn.Sequential(*list(backbone.children())[:-1], nn.AdaptiveAvgPool2d((1,1)), nn.Flatten()).to(DEVICE)
            self.cnn.eval()
            
            self.yolo = YOLO("yolov8s.pt")
            self.log_box.append("✅ SAD-mart Core: SYNCED")
        except Exception as e:
            self.log_box.append(f"❌ Error: {e}")

    def _load_video(self):
        if not self.lstm: return
        path, _ = QFileDialog.getOpenFileName(self, "Select Video", "", "Video (*.mp4 *.avi)")
        if path:
            self._stop()
            self.worker = InferenceWorker(path, self.yolo, self.cnn, self.lstm)
            self.worker.frame_ready.connect(self._on_frame)
            self.worker.start()

    def _on_frame(self, frame, results):
        h, w, ch = frame.shape
        qt_img = QImage(frame.data, w, h, ch*w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_img).scaled(self.video_label.width(), self.video_label.height(), Qt.KeepAspectRatio))
        
        max_prob = max([p for _, p, _ in results] + [0])
        n_susp = sum(1 for _, _, s in results if s)
        
        self.conf_bar.setValue(int(max_prob * 100))
        
        if n_susp > 0:
            self.alert_banner.setText(f"ALERT: {n_susp} SUSPICIOUS ENTITY")
            self.alert_banner.setStyleSheet("background: #c0392b; color: white; font-weight: bold;")
        else:
            self.alert_banner.setText("STATUS: ALL CLEAR")
            self.alert_banner.setStyleSheet("background: #27ae60; color: white; font-weight: bold;")
        
        QApplication.processEvents()

    def _stop(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())