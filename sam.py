import sys
import traceback
from pathlib import Path
import math

import numpy as np
import cv2
import torch
import platform
from PIL import Image
import clip

from PySide6.QtCore import QObject, QThread, Signal, Slot, Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QFileDialog, QStatusBar, QCheckBox,
)
from ultralytics import FastSAM

IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"

AVG_BEET_DIAMETER_MM = 110.0
BULK_DENSITY = 0.64
CALIBRATION_FACTOR = 1.0
NATURAL_SLOPE_DEG = 38.0


# ─────────────────────────── CLIP helpers ────────────────────────────
@torch.no_grad()
def multi_build_pile_vector(clip_model, device, alpha=0.4):
    """Считается ОДИН раз при старте. Возвращает нормализованный вектор.0.25"""
    target_prompts = ["heap, stack, stockpile, pile"]
    negative_prompts = ["empty agricultural field and dirt"]
    t = clip.tokenize(target_prompts).to(device)
    n = clip.tokenize(negative_prompts).to(device)
    t_emb = clip_model.encode_text(t)
    t_emb = (t_emb / t_emb.norm(dim=-1, keepdim=True)).mean(0, keepdim=True)
    n_emb = clip_model.encode_text(n)
    n_emb = (n_emb / n_emb.norm(dim=-1, keepdim=True)).mean(0, keepdim=True)
    v = t_emb - alpha * n_emb
    return v / v.norm(dim=-1, keepdim=True)

@torch.no_grad()
def build_pile_vector(clip_model, device, alpha=0.4):
    # В стандартном clip используется clip.tokenize() 0.22
    tokens = clip.tokenize([
        "heap, stack, stockpile, pile",
        "empty agricultural field and dirt, car, yellow",
    ]).to(device)

    text_embs = clip_model.encode_text(tokens)
    text_embs = text_embs / text_embs.norm(dim=-1, keepdim=True)

    # Вычитаем вектор поля (1) из вектора кучи свеклы (0)
    clean_vec = text_embs[0:1] - alpha * text_embs[1:2]
    return clean_vec / clean_vec.norm(dim=-1, keepdim=True)
    


def crop_mask_no_bg(image_bgr, mask_bool):
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    crop_img = image_bgr[y1:y2 + 1, x1:x2 + 1].copy()
    crop_mask = mask_bool[y1:y2 + 1, x1:x2 + 1]
    bg = np.full_like(crop_img, 128)
    result = np.where(crop_mask[..., None], crop_img, bg)
    return Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))


def compute_scale_mm_per_px(median_beet_px):
    if not median_beet_px or median_beet_px <= 0:
        return None
    return AVG_BEET_DIAMETER_MM / float(median_beet_px)


def _format_mm(mm):
    if mm is None:
        return "—"
    return f"{mm/1000:.2f}m" if mm >= 1000 else f"{mm:.0f}mm"


# ─────────────────────────── drawing helpers ──────────────────────────
def draw_mask_axes_from_info(frame, info):
    if info is None:
        return
    cx, cy = info["oriented_center"]
    L_px, H_px = info["oriented_major"], info["oriented_minor"]
    a = math.radians(info["oriented_angle"])
    ca, sa = math.cos(a), math.sin(a)
    hL = L_px / 2.0
    cv2.line(frame, (int(cx - hL * ca), int(cy - hL * sa)),
             (int(cx + hL * ca), int(cy + hL * sa)), (0, 255, 0), 2)
    hH = H_px / 2.0
    cv2.line(frame, (int(cx + hH * sa), int(cy - hH * ca)),
             (int(cx - hH * sa), int(cy + hH * ca)), (255, 128, 0), 2)


def _measure_mask(mask_bool):
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    contours, _ = cv2.findContours(
        mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    (rcx, rcy), (rw, rh), angle = cv2.minAreaRect(largest)
    if rw < rh:
        rw, rh = rh, rw
        angle += 90
    if angle >= 180:
        angle -= 180
    return {
        "bbox": (x_min, y_min, x_max, y_max),
        "oriented_major": float(rw),
        "oriented_minor": float(rh),
        "oriented_angle": float(angle),
        "oriented_center": (float(rcx), float(rcy)),
    }


def draw_pile_label(frame, bbox, score, info, median_size, scale, n_beets):
    """Единая extra-подпись для кучи. Только ASCII."""
    if bbox is None:
        return frame
    x1, y1 = int(bbox[0]), int(bbox[1])
    parts = [f"id=0", f"clip={score:.2f}"]
    if info is not None:
        L_px, H_px = info["oriented_major"], info["oriented_minor"]
        if scale:
            parts.append(f"L={L_px:.0f}px({_format_mm(L_px*scale)})")
            parts.append(f"H={H_px:.0f}px({_format_mm(H_px*scale)})")
        else:
            parts.append(f"L={L_px:.0f}px")
            parts.append(f"H={H_px:.0f}px")
    if median_size is not None:
        if scale:
            parts.append(f"D={median_size:.1f}px({AVG_BEET_DIAMETER_MM:.0f}mm)")
        else:
            parts.append(f"D={median_size:.1f}px")
    if n_beets > 0:
        parts.append(f"beets:{n_beets}")

    text = " | ".join(parts)
    font, s, th = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
    (tw, th_px), _ = cv2.getTextSize(text, font, s, th)
    tx = min(x1, frame.shape[1] - tw - 6)
    ty = max(y1 - 30, 14)
    cv2.rectangle(frame, (tx - 2, ty - th_px - 4),
                  (tx + tw + 4, ty + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (tx, ty),
                font, s, (0, 255, 255), th, cv2.LINE_AA)
    return frame


# ─────────────────────────── VideoWorker ──────────────────────────────
class VideoWorker(QObject):
    frame_ready = Signal(QImage)
    progress_updated = Signal(int, int)
    error_occurred = Signal(str)
    status_changed = Signal(str)
    video_loaded = Signal(int)

    def __init__(self):
        super().__init__()
        self._cap = None
        self._timer = None
        self._paused = True
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        # ── FastSAM (один инстанс на обе стадии) ──
        self._fastsam = None
        self._fastsam_imgsz_pile = 512
        self._fastsam_imgsz_beets = 640
        self._fastsam_conf = 0.7
        self._fastsam_iou = 0.9

        # ── CLIP ──
        self._clip_model = None
        self._clip_preprocess = None
        self._pile_vec = None
        self._pile_score_threshold = 0.22

        # ── Стадия 1: поиск кучи ──
        self._pile_interval = 10
        self._pile_last_frame = -999
        self._pile_score = 0.0
        self._pile_bbox = None
        self._pile_mask = None
        self._pile_stable_counter = 0
        self._pile_stable_min = 3
        self._pile_forget_after = 45
        self._pile_missing = 0
        self._pile_confirmed = False

        self._pile_min_area = 2000
        self._pile_max_area_frac = 0.60
        self._focus_margin = 0.20
        self._focus_anchor = None

        # ── Стадия 2: клубни ──
        self._beet_interval = 5
        self._beet_last_frame = -999
        self._beet_min_area = 50
        self._fastsam_contours_cache = []
        self._fastsam_median_size = None
        self._fastsam_n_found = 0
        self._beet_pile_bbox_snapshot = None

        self._frame_counter = 0

        # ── UI toggle ──
        self._use_fastsam = True

    # ────── lazy load ──────
    def _ensure_models(self):
        if self._fastsam is None:
            self.status_changed.emit("Загрузка FastSAM...")
            self._fastsam = FastSAM("FastSAM-s.pt")
            self._fastsam.to(self._device)
        if self._clip_model is None:
            self.status_changed.emit("Загрузка CLIP...")
            self._clip_model, self._clip_preprocess = clip.load("ViT-B/32", device=self._device)
            self._clip_model.eval()
            self._pile_vec = build_pile_vector(self._clip_model, self._device, alpha=0.4)
            self.status_changed.emit(f"Модели готовы ({self._device})")

    # ────── CLIP batch ──────
    @torch.no_grad()
    def _clip_scores_batch(self, pil_images):
        if not pil_images:
            return np.array([])
        tensors = torch.stack([self._clip_preprocess(p) for p in pil_images]).to(self._device)
        embs = self._clip_model.encode_image(tensors)
        embs = embs / embs.norm(dim=-1, keepdim=True)
        return (embs @ self._pile_vec.T).squeeze(-1).cpu().numpy()

    # ────── Стадия 1 ──────
    def _detect_pile(self, frame):
        """FastSAM на полном кадре → CLIP → лучшая маска кучи или None."""
        self._ensure_models()
        h, w = frame.shape[:2]

        results = self._fastsam(
            frame, retina_masks=True,
            imgsz=self._fastsam_imgsz_pile,
            conf=self._fastsam_conf, iou=self._fastsam_iou, verbose=False,
        )
        if not results or results[0].masks is None:
            return None, 0.0

        candidates = []
        for mask_tensor in results[0].masks.data:
            m = mask_tensor.cpu().numpy().astype(bool)
            area = int(m.sum())
            if area < self._pile_min_area:
                continue
            if area > self._pile_max_area_frac * h * w:
                continue
            candidates.append(m)

        if not candidates:
            return None, 0.0

        # batch CLIP
        crops = [crop_mask_no_bg(frame, m) for m in candidates]
        valid = [(i, c) for i, c in enumerate(crops) if c is not None]
        if not valid:
            return None, 0.0
        valid_idx = [i for i, _ in valid]
        valid_crops = [c for _, c in valid]
        scores = self._clip_scores_batch(valid_crops)

        best_local = int(np.argmax(scores))
        best_global = valid_idx[best_local]
        best_score = float(scores[best_local])
        if best_score < self._pile_score_threshold:
            return None, best_score
        return candidates[best_global], best_score

    def _update_pile_tracking(self, frame):
        mask, score = self._detect_pile(frame)
        if mask is None:
            self._pile_missing += 1
            if self._pile_missing > self._pile_forget_after:
                self._pile_bbox = None
                self._pile_mask = None
                self._pile_confirmed = False
                self._pile_stable_counter = 0
                self._focus_anchor = None
            return

        self._pile_missing = 0
        self._pile_score = score
        self._pile_stable_counter += 1

        ys, xs = np.where(mask)
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        w, h = x2 - x1, y2 - y1
        mx, my = w * self._focus_margin, h * self._focus_margin
        candidate = (x1 - mx, y1 - my, x2 + mx, y2 + my)

        # монотонное расширение якоря
        if self._focus_anchor is None:
            self._focus_anchor = candidate
        else:
            ax1, ay1, ax2, ay2 = self._focus_anchor
            self._focus_anchor = (
                min(ax1, candidate[0]), min(ay1, candidate[1]),
                max(ax2, candidate[2]), max(ay2, candidate[3]),
            )

        if self._pile_stable_counter >= self._pile_stable_min:
            self._pile_confirmed = True
            self._pile_bbox = (float(x1), float(y1), float(x2), float(y2))
            self._pile_mask = mask

    # ────── Стадия 2 ──────
    def _detect_beets(self, frame):
        """FastSAM на кропе bbox кучи → контуры клубней + медиана."""
        if self._pile_bbox is None:
            self._fastsam_contours_cache = []
            self._fastsam_median_size = None
            self._fastsam_n_found = 0
            return

        self._ensure_models()
        x1, y1, x2, y2 = self._pile_bbox
        pad = 10
        rx1 = max(0, int(x1) - pad)
        ry1 = max(0, int(y1) - pad)
        rx2 = min(frame.shape[1], int(x2) + pad)
        ry2 = min(frame.shape[0], int(y2) + pad)
        crop = frame[ry1:ry2, rx1:rx2]
        if crop.size == 0:
            return

        results = self._fastsam(
            crop, retina_masks=True,
            imgsz=self._fastsam_imgsz_beets,
            conf=self._fastsam_conf, iou=self._fastsam_iou, verbose=False,
        )
        if not results or results[0].masks is None:
            self._fastsam_contours_cache = []
            self._fastsam_median_size = None
            self._fastsam_n_found = 0
            return

        contours_all, diameters = [], []
        for i in range(len(results[0].masks.data)):
            m = results[0].masks.data[i]
            m_np = m.cpu().numpy() if m.is_cuda else m.numpy()
            m_bool = m_np > 0.5
            area = int(m_bool.sum())
            if area < self._beet_min_area:
                continue
            cnts, _ = cv2.findContours(
                m_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                c2 = c.copy()
                c2[:, 0, 0] += rx1
                c2[:, 0, 1] += ry1
                contours_all.append(c2)
            diameters.append(2.0 * math.sqrt(area / math.pi))

        self._fastsam_contours_cache = contours_all
        self._fastsam_median_size = float(np.median(diameters)) if diameters else None
        self._fastsam_n_found = len(diameters)

    # ────── Qt lifecycle ──────
    @Slot()
    def start(self):
        self._timer = QTimer()
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._process_frame)
        self._timer.start()

    @Slot(str)
    def load_video(self, path):
        self._reset_state()
        if self._cap is not None:
            self._cap.release()
        self._cap = self._open_capture_with_hw(path)
        if not self._cap.isOpened():
            self.error_occurred.emit(f"Не удалось открыть видео: {path}")
            self._cap = None
            return
        self._paused = False
        self.video_loaded.emit(int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.status_changed.emit(f"Открыто: {Path(path).name}")

    def _reset_state(self):
        self._pile_bbox = None
        self._pile_mask = None
        self._pile_score = 0.0
        self._pile_stable_counter = 0
        self._pile_missing = 0
        self._pile_confirmed = False
        self._pile_last_frame = -999
        self._beet_last_frame = -999
        self._focus_anchor = None
        self._fastsam_contours_cache = []
        self._fastsam_median_size = None
        self._fastsam_n_found = 0
        self._frame_counter = 0

    def _process_frame(self):
        if self._cap is None or not self._cap.isOpened() or self._paused:
            return
        ok, frame = self._cap.read()
        if not ok:
            self._paused = True
            self.status_changed.emit("Конец файла")
            return
        try:
            self._frame_counter += 1

            # Стадия 1 — раз в _pile_interval кадров
            if self._frame_counter - self._pile_last_frame >= self._pile_interval:
                self._pile_last_frame = self._frame_counter
                self._update_pile_tracking(frame)

            annotated = frame.copy()

            # Стадия 2 — только когда куча подтверждена
            if self._pile_confirmed and self._pile_bbox is not None:
                if self._frame_counter - self._beet_last_frame >= self._beet_interval:
                    self._beet_last_frame = self._frame_counter
                    self._detect_beets(frame)

                # контуры клубней (кеш)
                if self._fastsam_contours_cache:
                    cv2.drawContours(annotated, self._fastsam_contours_cache,
                                     -1, (255, 0, 255), 1)

                # bbox кучи
                bx1, by1, bx2, by2 = map(int, self._pile_bbox)
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 200, 0), 2)

                # ориентированные оси кучи
                if self._pile_mask is not None:
                    info = _measure_mask(self._pile_mask)
                    if info is not None:
                        draw_mask_axes_from_info(annotated, info)
                else:
                    info = None

                # extra-подпись
                scale = compute_scale_mm_per_px(self._fastsam_median_size)
                annotated = draw_pile_label(
                    annotated, self._pile_bbox, self._pile_score,
                    info, self._fastsam_median_size, scale, self._fastsam_n_found,
                )
            else:
                # ещё не подтверждено — рисуем прогресс стабильности
                cv2.putText(
                    annotated,
                    f"CLIP: {self._pile_score:.2f}  stable:{self._pile_stable_counter}/{self._pile_stable_min}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA,
                )

            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            self.frame_ready.emit(qimg)

            cur = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
            total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.progress_updated.emit(cur, total)
        except Exception as exc:
            traceback.print_exc()
            self.error_occurred.emit(f"Ошибка: {exc}")
            self._paused = True

    def _open_capture_with_hw(self, path):
        if IS_WINDOWS:
            try:
                cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG,
                    [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_D3D11])
                if cap.isOpened():
                    print(f"[INFO] FFmpeg+D3D11: {path}")
                    return cap
                cap.release()
            except Exception as e:
                print(f"[WARN] D3D11: {e}")
            try:
                cap = cv2.VideoCapture(path, cv2.CAP_MSMF)
                if cap.isOpened():
                    print(f"[INFO] MSMF: {path}")
                    return cap
                cap.release()
            except Exception as e:
                print(f"[WARN] MSMF: {e}")
        elif IS_LINUX:
            try:
                cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG,
                    [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
                if cap.isOpened():
                    print(f"[INFO] FFmpeg+HW: {path}")
                    return cap
                cap.release()
            except Exception as e:
                print(f"[WARN] HW: {e}")
        print(f"[INFO] FFmpeg: {path}")
        return cv2.VideoCapture(path)

    @Slot(bool)
    def set_use_fastsam(self, enabled):
        self._use_fastsam = bool(enabled)

    @Slot(bool)
    def set_paused(self, paused):
        self._paused = bool(paused)

    @Slot(int)
    def request_seek(self, frame_idx):
        if self._cap is None:
            return
        self._reset_state()
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))

    @Slot()
    def stop(self):
        if self._timer is not None:
            self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# ─────────────────────────── MainWindow ──────────────────────────────
class MainWindow(QMainWindow):
    request_load_video = Signal(str)
    request_stop = Signal()

    def __init__(self, worker, thread):
        super().__init__()
        self.worker = worker
        self.thread = thread
        self._paused = False

        self.setWindowTitle("Beet Pile — FastSAM + CLIP")
        self.resize(1280, 800)

        central = QWidget()
        layout = QVBoxLayout(central)

        self.video_label = QLabel("Видео не загружено")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(960, 540)
        self.video_label.setStyleSheet("background:#222;color:#ccc;font-size:16px;")
        layout.addWidget(self.video_label, stretch=1)

        controls = QHBoxLayout()
        self.btn_open = QPushButton("Открыть видео")
        self.btn_pause = QPushButton("Пауза")
        self.btn_pause.setEnabled(False)
        controls.addWidget(self.btn_open)
        controls.addWidget(self.btn_pause)
        controls.addWidget(QLabel("Confidence:"))
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(1, 100)
        self.conf_slider.setValue(30)
        self.conf_slider.setFixedWidth(200)
        controls.addWidget(self.conf_slider)
        self.conf_value_label = QLabel("30%")
        controls.addWidget(self.conf_value_label)
        controls.addStretch()
        layout.addLayout(controls)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        layout.addWidget(self.seek_slider)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Готов к работе")

        self.btn_open.clicked.connect(self.open_video)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.conf_slider.valueChanged.connect(self.on_conf_changed)
        self.seek_slider.sliderMoved.connect(self.worker.request_seek)

        self.request_load_video.connect(self.worker.load_video)
        self.request_stop.connect(self.worker.stop)
        self.worker.frame_ready.connect(self.display_frame)
        self.worker.progress_updated.connect(self.update_progress)
        self.worker.error_occurred.connect(self.show_error)
        self.worker.status_changed.connect(self.statusBar().showMessage)
        self.worker.video_loaded.connect(self.on_video_loaded)

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите видео", "",
            "Видео (*.mp4 *.avi *.mov *.mkv *.webm);;Все файлы (*.*)")
        if not path:
            return
        self.statusBar().showMessage("Открытие видео...")
        self.request_load_video.emit(path)
        self.btn_pause.setEnabled(True)
        self._paused = False
        self.btn_pause.setText("Пауза")

    def toggle_pause(self):
        self._paused = not self._paused
        self.worker.set_paused(self._paused)
        self.btn_pause.setText("Продолжить" if self._paused else "Пауза")

    def on_conf_changed(self, v):
        self.conf_value_label.setText(f"{v}%")
        self.worker._fastsam_conf = max(0.01, v / 100.0)

    def on_video_loaded(self, total):
        self.seek_slider.blockSignals(True)
        self.seek_slider.setRange(0, max(1, total - 1))
        self.seek_slider.setValue(0)
        self.seek_slider.blockSignals(False)

    def display_frame(self, qimg):
        pix = QPixmap.fromImage(qimg)
        self.video_label.setPixmap(pix.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def update_progress(self, cur, total):
        if total > 0 and not self.seek_slider.isSliderDown():
            self.seek_slider.blockSignals(True)
            self.seek_slider.setValue(cur)
            self.seek_slider.blockSignals(False)
        self.statusBar().showMessage(f"Кадр {cur} / {total}")

    def show_error(self, msg):
        self.statusBar().showMessage(f"Ошибка: {msg}", 8000)
        print(f"[ERROR] {msg}")

    def closeEvent(self, event):
        self.request_stop.emit()
        self.thread.quit()
        self.thread.wait(3000)
        event.accept()


def main():
    print("[INFO] Запуск приложения...")
    app = QApplication(sys.argv)
    thread = QThread()
    worker = VideoWorker()
    worker.moveToThread(thread)
    thread.started.connect(worker.start)
    thread.start()
    window = MainWindow(worker, thread)
    window.show()
    exit_code = app.exec()
    thread.quit()
    thread.wait(3000)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()