import sys
import tempfile
import traceback
from pathlib import Path
import numpy as np 
import cv2
import yaml
from PySide6.QtCore import QObject, QThread, Signal, Slot, QMutex, QMutexLocker, Qt,QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QFileDialog, QStatusBar, QCheckBox,
)
from ultralytics import YOLO,FastSAM
import torch
import platform
import math   # добавьте в шапку файла, если ещё нет

IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"

# Параметры партии и калибровки
AVG_BEET_DIAMETER_MM = 110.0     # средний диаметр клубня, мм
BULK_DENSITY = 0.64              # т/м³ насыпная плотность
CALIBRATION_FACTOR = 1.0         # поправка по весовой
NATURAL_SLOPE_DEG = 38.0         # угол естественного откоса свёклы

# Путь к статическому YAML трекера (лежит рядом с app.py)
TRACKER_YAML_PATH = str(Path(__file__).resolve().parent / "track.yaml")

def compute_scale_mm_per_px(median_beet_px):
    """мм на пиксель по эталонному диаметру клубня."""
    if not median_beet_px or median_beet_px <= 0:
        return None
    return AVG_BEET_DIAMETER_MM / float(median_beet_px)

def _format_mm(mm):
    """Красивый формат: 850mm, 1.72m."""
    if mm is None:
        return "—"
    if mm >= 1000:
        return f"{mm/1000:.2f}m"
    return f"{mm:.0f}mm"

def create_custom_tracker_yaml(track_buffer, track_high_thresh, match_thresh):
    config = {
        "tracker_type": "bytetrack",
        "track_high_thresh": track_high_thresh,
        "track_low_thresh": 0.1,
        "new_track_thresh": track_high_thresh,
        "track_buffer": max(1, track_buffer),
        "match_thresh": match_thresh,
        "fuse_score": True,
    }
    temp_path = Path(tempfile.gettempdir()) / "custom_bytetrack.yaml"
    with open(temp_path, "w") as f:
        yaml.dump(config, f)
    return str(temp_path)

def compute_mask_sizes(result, frame_shape):
    """
    Возвращает список dict (или None), по одному на каждый бокс/маску.
    Порядок соответствует result.boxes — это гарантирует ultralytics.
    """
    if result is None or result.masks is None or len(result.masks) == 0:
        return []
    H, W = frame_shape[:2]
    mask_data = result.masks.data
    out = []
    for i in range(len(mask_data)):
        m = mask_data[i]
        m = m.cpu().numpy() if m.is_cuda else m.numpy()
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        m_bool = m > 0.5
        if not m_bool.any():
            out.append(None)
            continue
        out.append(_measure_mask(m_bool))
    return out

def draw_mask_chords(frame, result, mask_sizes):
    """Рисует только хорды (без текста) — числа уходят в draw_extra_labels."""
    if result is None or result.masks is None or not mask_sizes:
        return frame
    H, W = frame.shape[:2]
    mask_data = result.masks.data
    for i, info in enumerate(mask_sizes):
        if info is None:
            continue
        m = mask_data[i]
        m = m.cpu().numpy() if m.is_cuda else m.numpy()
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        m_bool = m > 0.5

        # горизонтальная
        y = info["y_of_max_h"]
        xs_row = np.where(m_bool[y])[0]
        if len(xs_row) >= 2:
            cv2.line(frame, (int(xs_row[0]), y), (int(xs_row[-1]), y),
                     (0, 255, 0), 2)
        # вертикальная
        x = info["x_of_max_v"]
        ys_col = np.where(m_bool[:, x])[0]
        if len(ys_col) >= 2:
            cv2.line(frame, (x, int(ys_col[0])), (x, int(ys_col[-1])),
                     (255, 128, 0), 2)
    return frame

def draw_mask_axes(frame, result, mask_sizes):
    """Рисует оси ориентированного прямоугольника (minAreaRect):
       зелёная  — длина   (oriented_major, L),
       синяя    — высота  (oriented_minor, H).
       Это те же величины, что идут в расчёт объёма/массы."""
    if result is None or result.masks is None or not mask_sizes:
        return frame

    for info in mask_sizes:
        if info is None:
            continue

        cx, cy = info["oriented_center"]
        L_px = info["oriented_major"]
        H_px = info["oriented_minor"]
        angle_rad = math.radians(info["oriented_angle"])
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        # ── длинная ось (L) ─────────────────────────────────
        half_L = L_px / 2.0
        Lx1 = int(cx - half_L * cos_a); Ly1 = int(cy - half_L * sin_a)
        Lx2 = int(cx + half_L * cos_a); Ly2 = int(cy + half_L * sin_a)
        cv2.line(frame, (Lx1, Ly1), (Lx2, Ly2), (0, 255, 0), 2)

        # ── короткая ось (H), перпендикулярно длинной ───────
        half_H = H_px / 2.0
        # перпендикуляр к (cos, sin) — это (-sin, cos)
        Hx1 = int(cx + half_H * sin_a);  Hy1 = int(cy - half_H * cos_a)
        Hx2 = int(cx - half_H * sin_a);  Hy2 = int(cy + half_H * cos_a)
        cv2.line(frame, (Hx1, Hy1), (Hx2, Hy2), (255, 128, 0), 2)

    return frame

def _measure_mask(mask_bool):
    H, W = mask_bool.shape
    ys, xs = np.where(mask_bool)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    # ── габариты по осям X/Y (для кучи, лежащей горизонтально, это и есть основание×высота)
    bbox_w = x_max - x_min + 1
    bbox_h = y_max - y_min + 1
    area_px = int(mask_bool.sum())

    # ── max горизонтальная хорда (ВИЗУАЛЬНЫЙ ориентир, не основание) ──
    cols = np.arange(W, dtype=np.int32)[None, :]
    left  = np.where(mask_bool, cols, W).min(axis=1)
    right = np.where(mask_bool, cols, -1).max(axis=1)
    has_row = mask_bool.any(axis=1)
    row_chords = np.where(has_row, right - left + 1, 0)
    max_h = int(row_chords.max())
    y_of_max_h = int(np.argmax(row_chords))

    # ── max вертикальная хорда (ВИЗУАЛЬНЫЙ ориентир, не высота) ──
    rows = np.arange(H, dtype=np.int32)[:, None]
    top    = np.where(mask_bool, rows, H).min(axis=0)
    bottom = np.where(mask_bool, rows, -1).max(axis=0)
    has_col = mask_bool.any(axis=0)
    col_chords = np.where(has_col, bottom - top + 1, 0)
    max_v = int(col_chords.max())
    x_of_max_v = int(np.argmax(col_chords))

    # ── oriented bbox — ИСТИННЫЕ габариты, устойчивы к повороту ──
    contours, _ = cv2.findContours(
        mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        (rcx, rcy), (rw, rh), angle = cv2.minAreaRect(largest)
        if rw < rh:
            rw, rh = rh, rw
            angle += 90
        if angle >= 180:
            angle -= 180
    else:
        rw = rh = angle = 0.0
        rcx = rcy = 0.0

    return {
        # Габариты по осям — для горизонтальной кучи равны oriented
        "bbox_w": bbox_w, "bbox_h": bbox_h,
        "area_px": area_px,
        "bbox": (x_min, y_min, x_max, y_max),
        # Истинные габариты с учётом поворота
        "oriented_major": float(rw),      # → «основание» / длина
        "oriented_minor": float(rh),      # → «высота» поперёк
        "oriented_angle": float(angle),
        "oriented_center": (float(rcx), float(rcy)),
    }

def draw_extra_labels(frame, result, mask_sizes=None, median_size=None,
                      scale_mm_per_px=None, n_beets=0, offset=30):
    if result.boxes is None:
        return frame
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.55, 1
    H_img, W_img = frame.shape[:2]

    for i, box in enumerate(result.boxes):
        x1, y1, _, _ = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        track_id = int(box.id[0]) if box.id is not None else -1

        parts = []
        if track_id >= 0:
            parts.append(f"id={track_id}")
        parts.append(f"conf={conf*100:.0f}%")

        # ── Габариты кучи (px + метры) ───────────────────────
        if mask_sizes and i < len(mask_sizes) and mask_sizes[i] is not None:
            s = mask_sizes[i]
            L_px = s["oriented_major"]
            H_px = s["oriented_minor"]
            if scale_mm_per_px:
                L_mm = L_px * scale_mm_per_px
                H_mm = H_px * scale_mm_per_px
                parts.append(f"L={L_px:.0f}px({_format_mm(L_mm)})")
                parts.append(f"H={H_px:.0f}px({_format_mm(H_mm)})")
            else:
                parts.append(f"L={L_px:.0f}px")
                parts.append(f"H={H_px:.0f}px")

        # ── Медианный диаметр клубня (px + метры) ────────────
        if median_size is not None:
            if scale_mm_per_px:
                parts.append(f"D={median_size:.1f}px({AVG_BEET_DIAMETER_MM:.0f}mm)")
            else:
                parts.append(f"D={median_size:.1f}px")
        else:
            parts.append("D=--")

        # ── Количество найденных клубней ────────────────────
        if n_beets > 0:
            parts.append(f"beets:{n_beets}")

        my_text = " | ".join(parts)

        tx, ty = x1, max(y1 - offset, 12)
        (tw, th), _ = cv2.getTextSize(my_text, font, scale, thick)
        # не вылезать за правый край
        if tx + tw > W_img - 4:
            tx = max(2, W_img - tw - 4)

        cv2.rectangle(frame, (tx - 2, ty - th - 4),
                      (tx + tw + 4, ty + 4), (0, 0, 0), -1)
        cv2.putText(frame, my_text, (tx, ty),
                    font, scale, (0, 255, 255), thick, cv2.LINE_AA)
    return frame
class VideoWorker(QObject):
    frame_ready = Signal(QImage)
    progress_updated = Signal(int, int)
    error_occurred = Signal(str)
    status_changed = Signal(str)
    video_loaded = Signal(int)

    def __init__(self, model_path):
        super().__init__()
        self.model_path = model_path
        self._cap = None
        self._model = None
        self._conf = 0.25
        self._paused = True
        self._tracker_yaml = self._tracker_yaml = TRACKER_YAML_PATH
        self._tracker_params = None
        self._timer = None
        self._pending_seek = None    # последний запрошенный кадр; -1 применений за такт
        # ── ROI: доли от размера кадра ─────────────────────────────
        # (0.5, 0.5) — центр кадра. объект правее → cx_center=0.65
        self.roi_cx = 0.65          # центр ROI по X, 0=левый край, 1=правый
        self.roi_cy = 0.50          # центр ROI по Y
        self.roi_width = 0.40       # ширина ROI (доля от ширины кадра)
        self.roi_height = 0.80      # высота ROI
        
        self._fastsam = None
        self._use_fastsam = False          # выключено по умолчанию
        self._fastsam_imgsz = 640          # компромисс скорость/качество на ROI
        self._fastsam_conf = 0.3           # порог для кандидатов
        self._fastsam_iou = 0.7            # NMS внутри FastSAM
        self._fastsam_min_area = 3       # px² — отсечь слишком мелкие маски

        # ── Кэш результатов FastSAM ──────────────────────────────────
        self._fastsam_masks_cache = []       # список бинарных масок (H, W) в координатах кадра
        self._fastsam_median_size = None     # медианный эквивалентный диаметр, px
        self._fastsam_last_frame = -999      # номер кадра последнего вызова
        self._fastsam_interval = 5           # вызывать раз в 5 кадров (настройте под FPS)
        self._frame_counter = 0              # счётчик кадров
        self._id_stable_counter = {}
        self._id_missing_counter = {}
        self._stable_conf_threshold = 0.70
        self._stable_min_frames = 5
        self._stable_forget_after = 30
        self._fastsam_n_found = 0

        # ── Фокус на области первого нахождения ─────────────────────
        self._focus_anchor = None               # (x1, y1, x2, y2), расширяется только вверх/вниз/влево/вправо
        self._focus_margin = 0.30               # +30% к bbox по каждой стороне
        self._focus_min_stable = 3              # кадров подряд до фиксации
        self._focus_frames_seen = 0
        self._focus_conf_threshold = 0.70       # только уверенные детекции создают/расширяют якорь
        self._focus_enabled = True
        
        # ── Маскирование фона под клубнями ──
        self._beet_bg_color = (0, 0, 0)         # чёрный фон; альтернатива: (128,128,128) серый
        self._beet_mask_dilate = 5              # px, расширение маски кучи (чтобы не срезать края)
        self._beet_max_pile_frac = 0.50         # отбрасывать найденные "объекты" размером ≥ 50% кучи

    def _reset_state(self):
        self._focus_anchor = None
        self._focus_frames_seen = 0
        self._fastsam_contours_cache = []
        self._fastsam_median_size = None
        self._fastsam_n_found = 0
        self._fastsam_last_frame = -999
        self._frame_counter = 0
        self._pending_seek = None
        # счётчики стабильности — сбрасываем, иначе ByteTrack переиспользует ID
        self._id_stable_counter.clear()
        self._id_missing_counter.clear()
    
    def _update_stable_ids(self, filtered):
        """Обновляет счётчики стабильности для каждого track_id.
        Вызывается на детекциях ПОСЛЕ ROI-фильтра, но ДО фильтра стабильности."""
        if filtered is None or filtered.boxes is None or filtered.boxes.id is None:
            # даже без детекций нужно «стареть» отсутствующие ID
            self._age_missing_ids(set())
            return

        ids = filtered.boxes.id
        confs = filtered.boxes.conf
        ids_np = ids.cpu().numpy().astype(int) if isinstance(ids, torch.Tensor) \
                else np.asarray(ids, dtype=int)
        confs_np = confs.cpu().numpy() if isinstance(confs, torch.Tensor) \
                else np.asarray(confs)

        current_ids = set()
        for tid, conf in zip(ids_np, confs_np):
            tid = int(tid)
            current_ids.add(tid)
            if float(conf) >= self._stable_conf_threshold:
                self._id_stable_counter[tid] = self._id_stable_counter.get(tid, 0) + 1
            else:
                # conf ниже порога — счётчик «подряд» сбрасывается
                current = self._id_stable_counter.get(tid, 0)
                self._id_stable_counter[tid] = max(0, current - 1)
            self._id_missing_counter[tid] = 0

        self._age_missing_ids(current_ids)


    def _age_missing_ids(self, current_ids):
        """Увеличивает счётчик отсутствия и забывает ID, которых давно нет."""
        for tid in list(self._id_stable_counter.keys()):
            if tid not in current_ids:
                self._id_missing_counter[tid] = self._id_missing_counter.get(tid, 0) + 1
                if self._id_missing_counter[tid] > self._stable_forget_after:
                    self._id_stable_counter.pop(tid, None)
                    self._id_missing_counter.pop(tid, None)


    def _filter_by_stable_ids(self, filtered):
        """Оставляет только детекции, чьи track_id набрали self._stable_min_frames
        кадров подряд с conf >= self._stable_conf_threshold."""
        if filtered is None or filtered.boxes is None or filtered.boxes.id is None:
            return filtered
        ids = filtered.boxes.id
        ids_np = ids.cpu().numpy().astype(int) if isinstance(ids, torch.Tensor) \
                else np.asarray(ids, dtype=int)
        keep = [i for i, tid in enumerate(ids_np)
                if self._id_stable_counter.get(int(tid), 0) >= self._stable_min_frames]
        if not keep:
            return None
        return filtered[keep]

    def _update_focus_anchor(self, filtered):
        """Первый устойчиво найденный объект фиксируется как центр внимания.
        Якорь расширяется на self._focus_margin, чтобы отслеживать небольшое движение."""
        if self._focus_anchor is not None or filtered is None or len(filtered.boxes) == 0:
            return
        self._focus_frames_seen += 1
        if self._focus_frames_seen < self._focus_min_stable:
            return

        # самая крупная куча на текущем кадре
        areas = (filtered.boxes.xyxy[:, 2] - filtered.boxes.xyxy[:, 0]) * \
                (filtered.boxes.xyxy[:, 3] - filtered.boxes.xyxy[:, 1])
        idx = int(areas.argmax().item()) if hasattr(areas, "item") else int(areas.argmax())
        x1, y1, x2, y2 = filtered.boxes.xyxy[idx].tolist()
        w, h = x2 - x1, y2 - y1
        mx, my = w * self._focus_margin, h * self._focus_margin
        self._focus_anchor = (x1 - mx, y1 - my, x2 + mx, y2 + my)
        self.status_changed.emit(
            f"Фокус зафиксирован: bbox ({int(x1)},{int(y1)})–({int(x2)},{int(y2)}) "
            f"с запасом ±{int(mx)}×{int(my)}px"
        )


    def _apply_focus_filter(self, filtered):
        """Дополнительный фильтр: центр детекции должен попадать в focus-якорь.
        Работает ПОСЛЕ _filter_by_roi. Трекинг не ломает — ID те же."""
        if not self._focus_enabled or self._focus_anchor is None or filtered is None:
            return filtered
        ax1, ay1, ax2, ay2 = self._focus_anchor
        xyxy = filtered.boxes.xyxy
        cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
        cy = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
        keep_mask = (cx >= ax1) & (cx <= ax2) & (cy >= ay1) & (cy <= ay2)
        keep = keep_mask.nonzero(as_tuple=True)[0].tolist()
        if not keep:
            return None
        return filtered[keep]


    def reset_focus(self):
        """Сброс якоря — для повторного поиска после смены видео/перемотки."""
        self._focus_anchor = None
        self._focus_frames_seen = 0

    def _run_fastsam(self, frame, filtered):
        """FastSAM на кропе bbox самой крупной кучи.
        Фон заливается uniform-цветом по маске кучи, чтобы модель видела только клубни."""
        if not self._use_fastsam or filtered is None or len(filtered.boxes) == 0:
            return

        self._ensure_fastsam()
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # ── 1. Bbox самой крупной кучи ──
        areas_boxes = (filtered.boxes.xyxy[:, 2] - filtered.boxes.xyxy[:, 0]) * \
                    (filtered.boxes.xyxy[:, 3] - filtered.boxes.xyxy[:, 1])
        if isinstance(areas_boxes, torch.Tensor):
            idx = int(torch.argmax(areas_boxes).item())
        else:
            idx = int(np.argmax(areas_boxes))
        hx1, hy1, hx2, hy2 = map(int, filtered.boxes.xyxy[idx].tolist())

        # ── 2. Кроп с паддингом ──
        pad = 10
        rx1 = max(0, hx1 - pad)
        ry1 = max(0, hy1 - pad)
        rx2 = min(frame.shape[1], hx2 + pad)
        ry2 = min(frame.shape[0], hy2 + pad)
        roi_crop = frame[ry1:ry2, rx1:rx2]
        if roi_crop.size == 0:
            self._fastsam_n_found = 0
            return

        # ── 3. Маскирование фона по маске кучи ──
        pile_area = 0
        if filtered.masks is not None and idx < len(filtered.masks.data):
            m_tensor = filtered.masks.data[idx]
            m_np = m_tensor.cpu().numpy() if m_tensor.is_cuda else m_tensor.numpy()
            # маски YOLO при retina_masks=False приходят в imgsz (640) — ресайзим к кадру
            if m_np.shape != frame.shape[:2]:
                m_np = cv2.resize(m_np, (frame.shape[1], frame.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
            crop_mask = (m_np[ry1:ry2, rx1:rx2] > 0.5).astype(np.uint8)
            if self._beet_mask_dilate > 0:
                k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (self._beet_mask_dilate * 2 + 1, self._beet_mask_dilate * 2 + 1))
                crop_mask = cv2.dilate(crop_mask, k, iterations=1)
            pile_area = int(crop_mask.sum())
            bg = np.full_like(roi_crop, self._beet_bg_color)
            roi_crop = np.where(crop_mask[..., None].astype(bool), roi_crop, bg)

        # ── 4. Инференс FastSAM ──
        fast_res = self._fastsam(
            roi_crop,
            device=device,
            retina_masks=True,          # ← ВАЖНО: маски в разрешении roi_crop
            imgsz=self._fastsam_imgsz,
            conf=self._fastsam_conf,
            iou=self._fastsam_iou,
            verbose=False,
        )

        if fast_res[0].masks is None:
            self._fastsam_contours_cache = []
            self._fastsam_median_size = None
            self._fastsam_n_found = 0
            return

        # ── 5. Фильтр масок + перенос контуров в кадр ──
        max_single = pile_area * self._beet_max_pile_frac if pile_area > 0 else float("inf")
        contours_all, diameters = [], []

        for i in range(len(fast_res[0].masks.data)):
            m = fast_res[0].masks.data[i]
            m_np = m.cpu().numpy() if m.is_cuda else m.numpy()
            m_bool = m_np > 0.5
            area_px = int(m_bool.sum())
            if area_px < self._fastsam_min_area:
                continue
            if area_px > max_single:
                continue   # это сама куча, а не клубень

            cnts, _ = cv2.findContours(
                m_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                c_shifted = c.copy()
                c_shifted[:, 0, 0] += rx1
                c_shifted[:, 0, 1] += ry1
                contours_all.append(c_shifted)

            diameters.append(2.0 * np.sqrt(area_px / np.pi))

        self._fastsam_contours_cache = contours_all
        self._fastsam_median_size = float(np.median(diameters)) if diameters else None
        self._fastsam_n_found = len(diameters)
    
    def _filter_by_roi(self, result, frame_shape):
        """
        Оставляет только детекции, чей центр попадает в прямоугольник ROI.
        ROI задан центром (roi_cx, roi_cy) и размерами (roi_width, roi_height),
        все значения — доли от ширины/высоты кадра.
        """
        if result is None or result.boxes is None or len(result.boxes) == 0:
            return None

        h, w = frame_shape[:2]
        half_w = (w * self.roi_width) / 2.0
        half_h = (h * self.roi_height) / 2.0
        cx_center = w * self.roi_cx
        cy_center = h * self.roi_cy

        cx_min = max(0.0, cx_center - half_w)
        cx_max = min(float(w), cx_center + half_w)
        cy_min = max(0.0, cy_center - half_h)
        cy_max = min(float(h), cy_center + half_h)

        xyxy = result.boxes.xyxy
        cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
        cy = (xyxy[:, 1] + xyxy[:, 3]) / 2.0

        mask = (cx >= cx_min) & (cx <= cx_max) & (cy >= cy_min) & (cy <= cy_max)
        keep = mask.nonzero(as_tuple=True)[0].tolist()
        if not keep:
            return None
        return result[keep]

    @Slot(bool)
    def set_use_fastsam(self, enabled):
        self._use_fastsam = bool(enabled)
        if enabled and self._fastsam is None:
            self._ensure_fastsam()

    def _ensure_fastsam(self):
        if self._fastsam is not None:
            return
        self.status_changed.emit("Загрузка FastSAM...")
        self._fastsam = FastSAM("FastSAM-s.pt")   # автоскачивание при первом запуске
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._fastsam.to(device)
        self.status_changed.emit(f"FastSAM загружен ({device})")

    @Slot()
    def start(self):
        """Вызывается через thread.started — уже в рабочем потоке."""
        self._timer = QTimer()
        self._timer.setInterval(16)           # ~60 fps cap
        self._timer.timeout.connect(self._process_frame)
        self._timer.start()

    @Slot(str)
    def load_video(self, path):
        self._reset_state()
        self._fastsam_contours_cache = []
        self._fastsam_median_size = None
        self._fastsam_last_frame = -999
        self._frame_counter = 0
        # освободить предыдущий захват
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cap = self._open_capture_with_hw(path)
        if not self._cap.isOpened():
            self.error_occurred.emit(f"Не удалось открыть видео: {path}")
            self._cap = None
            return
        if self._model is None:
            self.status_changed.emit("Загрузка модели YOLO...")
            self._model = YOLO(self.model_path)
            self.status_changed.emit("Модель загружена")
        # сброс трекера, чтобы ID начинались с нуля
        try:
            if self._model.predictor and hasattr(self._model.predictor, "trackers"):
                for t in self._model.predictor.trackers:
                    t.reset()
        except Exception:
            pass
        self._paused = False
        self.video_loaded.emit(int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.status_changed.emit(f"Открыто: {Path(path).name}")

    def _process_frame(self):
        if self._cap is None or not self._cap.isOpened() or self._paused:
            return
        
        # ── Seek применяется ВСЕГДА, в том числе на паузе ──
        if self._pending_seek is not None:
            target = self._pending_seek
            self._pending_seek = None
            self._reset_state()
            # сброс YOLO-трекера, иначе ByteTrack «держит» старую кучу
            try:
                if self._model and self._model.predictor:
                    for t in self._model.predictor.trackers:
                        t.reset()
            except Exception:
                pass
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)

            # показать кадр в новой позиции (даже на паузе)
            ok, frame = self._cap.read()
            if ok:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w,
                            QImage.Format.Format_RGB888).copy()
                self.frame_ready.emit(qimg)

            actual = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
            total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.progress_updated.emit(max(0, actual - 1), total)

        if self._paused:
            return
        
        ok, frame = self._cap.read()
        if not ok:
            self._paused = True
            self.status_changed.emit("Конец файла")
            return
        try:
            self._frame_counter += 1
            params = (30, self._conf, 0.8)
            if params != self._tracker_params:
                self._tracker_params = params

            results = self._model.track(
                frame, persist=True, conf=self._conf, iou=0.5,
                tracker=self._tracker_yaml, retina_masks=False, verbose=False, half=True, imgsz=512
            )
            
            filtered = self._filter_by_roi(results[0], frame.shape)
            # 1) обновляем счётчики стабильности на всех детекциях после ROI
            self._update_stable_ids(filtered)
            # 2) оставляем только «созревшие» ID
            filtered = self._filter_by_stable_ids(filtered)
            # 3) фокус по якорю
            filtered = self._apply_focus_filter(filtered)

            if filtered is not None:
                self._update_focus_anchor(filtered)
                mask_sizes = compute_mask_sizes(filtered, frame.shape)
                
                annotated = filtered.plot(masks=True, labels=False, conf=False)

                # FastSAM раз в N кадров
                if (self._frame_counter - self._fastsam_last_frame) >= self._fastsam_interval:
                    self._fastsam_last_frame = self._frame_counter
                    self._run_fastsam(frame, filtered)

                if self._use_fastsam and self._fastsam_contours_cache:
                    cv2.drawContours(annotated, self._fastsam_contours_cache, -1, (255, 0, 255), 1)

                # ── ОДИН вызов extra-подписи ──────────────────────────────
                scale_mm_per_px = compute_scale_mm_per_px(self._fastsam_median_size)
                annotated = draw_extra_labels(
                    annotated, filtered,
                    mask_sizes=mask_sizes,
                    median_size=self._fastsam_median_size,
                    scale_mm_per_px=scale_mm_per_px,
                    n_beets=self._fastsam_n_found,
                )
                annotated = draw_mask_axes(annotated, filtered, mask_sizes)
            else:
                annotated = frame.copy()
            
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w,
                          QImage.Format.Format_RGB888).copy()
            self.frame_ready.emit(qimg)

            cur = max(0, int(self._cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)   # ← -1
            total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.progress_updated.emit(cur, total)
        except Exception as exc:
            traceback.print_exc()
            self.error_occurred.emit(f"Ошибка: {exc}")
            self._paused = True

    def _open_capture_with_hw(self, path):
        if IS_WINDOWS:
            # Windows: D3D11 → MSMF → обычный FFmpeg
            try:
                cap = cv2.VideoCapture(
                    path, cv2.CAP_FFMPEG,
                    [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_D3D11],
                )
                if cap.isOpened():
                    print(f"[INFO] FFmpeg+D3D11: {path}")
                    return cap
                cap.release()
            except Exception as e:
                print(f"[WARN] D3D11 недоступен: {e}")
            try:
                cap = cv2.VideoCapture(path, cv2.CAP_MSMF)
                if cap.isOpened():
                    print(f"[INFO] MSMF: {path}")
                    return cap
                cap.release()
            except Exception as e:
                print(f"[WARN] MSMF недоступен: {e}")
        elif IS_LINUX:
            # Linux: VA-API (Intel/AMD) через FFmpeg
            try:
                cap = cv2.VideoCapture(
                    path, cv2.CAP_FFMPEG,
                    [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY],
                )
                if cap.isOpened():
                    print(f"[INFO] FFmpeg + HW accel: {path}")
                    return cap
                cap.release()
            except Exception as e:
                print(f"[WARN] HW accel недоступен: {e}")
        print(f"[INFO] Обычный FFmpeg: {path}")
        return cv2.VideoCapture(path)
    
    @Slot(float)
    def set_conf_threshold(self, value):
        self._conf = max(0.01, float(value))

    @Slot(bool)
    def set_paused(self, paused):
        self._paused = bool(paused)

    @Slot(int)
    def request_seek(self, frame_idx):
        self._pending_seek = int(frame_idx)

    @Slot()
    def stop(self):
        if self._timer is not None:
            self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class MainWindow(QMainWindow):
    request_load_video = Signal(str)
    fastsam_toggled = Signal(bool)   # ← новый сигнал
    
    def __init__(self, worker, thread):
        super().__init__()
        self.worker = worker
        self.thread = thread
        self._paused = False

        self.setWindowTitle("YOLO Tracking Tuner")
        self.resize(1280, 800)

        central = QWidget()
        layout = QVBoxLayout(central)

        self.video_label = QLabel("Видео не загружено\n\nНажмите «Открыть видео»")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(960, 540)
        self.video_label.setStyleSheet("background:#222; color:#ccc; font-size:16px;")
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
        self.conf_slider.setValue(50)
        self.conf_slider.setFixedWidth(200)
        controls.addWidget(self.conf_slider)
        self.conf_value_label = QLabel("50%")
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
        self.seek_slider.sliderReleased.connect(self._on_seek_released)
        # В MainWindow.__init__, после настройки conf_slider
        self.fastsam_checkbox = QCheckBox("Сегментировать клубни")
        self.fastsam_checkbox.setChecked(False)
        controls.addWidget(self.fastsam_checkbox)

        self.request_load_video.connect(self.worker.load_video)
        self.worker.frame_ready.connect(self.display_frame)
        self.worker.progress_updated.connect(self.update_progress)
        self.worker.error_occurred.connect(self.show_error)
        self.worker.status_changed.connect(self.statusBar().showMessage)
        self.worker.video_loaded.connect(self.on_video_loaded)
        
        self.fastsam_checkbox.toggled.connect(self.fastsam_toggled)
        self.fastsam_toggled.connect(self.worker.set_use_fastsam)

    def _on_seek_released(self):
        self.worker.request_seek(self.seek_slider.value())

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите видео", "",
            "Видео (*.mp4 *.avi *.mov *.mkv *.webm);;Все файлы (*.*)",
        )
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
        self.worker.set_conf_threshold(v / 100.0)

    def on_video_loaded(self, total):
        self.seek_slider.blockSignals(True)
        self.seek_slider.setRange(0, max(1, total - 1))
        self.seek_slider.setValue(0)
        self.seek_slider.blockSignals(False)

    def display_frame(self, qimg):
        pix = QPixmap.fromImage(qimg)
        self.video_label.setPixmap(
            pix.scaled(self.video_label.size(),
                       Qt.AspectRatioMode.KeepAspectRatio,
                       Qt.TransformationMode.FastTransformation)
        )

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
        self.worker.stop()
        self.thread.quit()
        self.thread.wait(3000)
        event.accept()


def main():
    print("[INFO] Запуск приложения...")
    app = QApplication(sys.argv)

    model_path = "yolo.pt"
    if not Path(model_path).exists():
        print(f"[WARN] Модель не найдена: {model_path}, использую yolo11n-seg.pt")
        model_path = "yolo11n-seg.pt"

    thread = QThread()
    worker = VideoWorker(model_path)
    worker.moveToThread(thread)
    thread.started.connect(worker.start)     # <-- НОВОЕ: таймер создаётся в рабочем потоке
    thread.start()

    window = MainWindow(worker, thread)
    window.show()

    exit_code = app.exec()
    thread.quit()
    thread.wait(3000)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
