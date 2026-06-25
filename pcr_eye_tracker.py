#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
K1 /dev/video20 P-CR（Pupil-Corneal Reflection）眼动追踪调试程序

原理：
    P-CR 向量 = 瞳孔中心 P - 角膜反射高光中心 CR
    使用 P-CR 向量而非瞳孔绝对坐标，可降低小范围头部平移造成的影响。
    通过 9 点标定，把 P-CR 向量映射到屏幕像素坐标。

硬件前提：
    1. 摄像头需能看到单个稳定的近红外 LED 角膜反射高光（glint）。
    2. 眼睛尽量占画面较大区域；建议先按 r 框选眼部 ROI。
    3. 本程序默认“暗瞳孔”模式：瞳孔在近红外图像中应比周围更暗。
       若你的镜头是亮瞳孔方案，需要调整 detect_pupil() 的阈值方向。

快捷键：
    r        框选眼部 ROI（强烈建议第一次运行执行）
    c        进入 9 点标定
    空格     标定时采样当前点；每个点采集若干个有效 P-CR 向量后自动进入下一点
    x        取消标定
    s        保存当前标定
    l        读取当前目录 pcr_calibration.npz
    q / ESC 退出

依赖：
    pip install numpy opencv-python
运行：
    python3 pcr_eye_tracker.py
    python3 pcr_eye_tracker.py --device /dev/video20 --width 640 --height 480
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


CALIBRATION_FILE = "pcr_calibration.npz"


def get_screen_size() -> Tuple[int, int]:
    """优先用 Tk 获取桌面尺寸；无图形 Tk 时使用保守默认值。"""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        if w > 0 and h > 0:
            return int(w), int(h)
    except Exception:
        pass
    return 1920, 1080


@dataclass
class Detection:
    pupil: Optional[Tuple[float, float]]
    glint: Optional[Tuple[float, float]]
    pupil_ellipse: Optional[Tuple]
    pupil_mask: np.ndarray
    glint_mask: np.ndarray
    confidence: float


class PCRTracker:
    def __init__(
        self,
        device: str,
        width: int = 640,
        height: int = 480,
        stdout: bool = False,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.stdout = stdout

        self.screen_w, self.screen_h = get_screen_size()
        self.cap: Optional[cv2.VideoCapture] = None
        self.roi: Optional[Tuple[int, int, int, int]] = None

        # ---- 可根据实际红外画面微调的参数 ----
        self.glint_threshold = 160       # 高于此亮度的点进入角膜反射候选
        self.glint_min_area = 200
        self.glint_max_area = 2000
        self.pupil_offset = 15           # 基于 ROI 的低亮度分位数确定瞳孔阈值
        self.pupil_min_area = 30
        self.pupil_max_area = 50000
        self.ema_alpha = 0.15            # 适配 120fps：原 30fps 下 0.35 等效时间常数 ~80ms，
                                          # 120fps 下 0.15 → 等效 ~55ms，响应略快且足够平滑
        self.max_jump_px = 400.0          # 单帧异常跳变阈值
        self.samples_per_point = 12      # 每个校准点采样数

        self.prev_pupil: Optional[np.ndarray] = None
        self.prev_glint: Optional[np.ndarray] = None
        self.smoothed_vector: Optional[np.ndarray] = None
        self.last_stdout_time = 0.0

        # 标定：二阶多项式映射特征 [vx, vy, vx², vx*vy, vy², 1] -> [screen_x, screen_y]
        self.map_matrix: Optional[np.ndarray] = None
        self.calib_vectors: list[np.ndarray] = []
        self.calib_screen_pts: list[np.ndarray] = []
        self.calibration_mode = False
        self.calib_index = 0
        self.calib_samples: list[np.ndarray] = []

        margin_x = int(self.screen_w * 0.12)
        margin_y = int(self.screen_h * 0.14)
        xs = [margin_x, self.screen_w // 2, self.screen_w - margin_x]
        ys = [margin_y, self.screen_h // 2, self.screen_h - margin_y]
        self.calib_targets = [(x, y) for y in ys for x in xs]

    def open(self) -> None:
        # /dev/video20 直接传路径比索引 20 更稳，避免设备号被 OpenCV 重新解释。
        self.cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"无法打开 {self.device}。请先执行：v4l2-ctl --list-devices，确认设备路径。"
            )

        # 部分 UVC 摄像头支持 MJPG；不支持时 set 会被忽略，不影响运行。
        # MJPG 解码开销低于 YUYV，有利于达到 120fps。
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, 120)      # 请求 120fps
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 最小化帧延迟

        # 关闭摄像头自动曝光/白平衡，锁定为手动模式（红外场景下自动调节有害）
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # 1 = manual mode (V4L2)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)

        actual_w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.actual_width  = actual_w
        self.actual_height = actual_h
        self.actual_fps    = actual_fps
        print(f"[PCR] 已打开 {self.device}，实际分辨率：{actual_w}x{actual_h}，"
              f"帧率：{actual_fps:.0f}fps")
        print("[PCR] 请保证红外 LED 在眼球表面形成一个稳定、很亮的小高光点。")

    @staticmethod
    def _largest_reasonable_contour(
        contours: list[np.ndarray],
        min_area: float,
        max_area: float,
        aspect_min: float,
        aspect_max: float,
        previous: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        best = None
        best_score = -1e18

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if h <= 0:
                continue
            aspect = w / float(h)
            if not (aspect_min <= aspect <= aspect_max):
                continue

            m = cv2.moments(contour)
            if m["m00"] == 0:
                continue
            center = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]], dtype=np.float32)

            # 面积越合理、与上帧越接近，得分越高。
            score = area
            if previous is not None:
                score -= 2.0 * float(np.linalg.norm(center - previous))
            if score > best_score:
                best_score = score
                best = contour
        return best

    def detect(self, frame: np.ndarray) -> Detection:
        h0, w0 = frame.shape[:2]
        if self.roi is None:
            x, y, w, h = 0, 0, w0, h0
        else:
            x, y, w, h = self.roi
            x = max(0, min(x, w0 - 1))
            y = max(0, min(y, h0 - 1))
            w = max(1, min(w, w0 - x))
            h = max(1, min(h, h0 - y))

        roi_bgr = frame[y:y + h, x:x + w]
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # ================================================================
        # 1) 先检测瞳孔 P（暗、椭圆、面积合理）
        #    必须先拿到瞳孔中心和半径，才能在第 2 步用它约束 glint 的选择。
        # ================================================================
        dark_base = float(np.percentile(blur, 2))
        pupil_threshold = min(120, max(8, int(dark_base + self.pupil_offset)))
        _, pupil_mask = cv2.threshold(
            blur, pupil_threshold, 255, cv2.THRESH_BINARY_INV
        )

        # 用大核闭运算先填补高光空洞（此时还没 glint_mask，形态学弥补）
        pupil_mask = cv2.morphologyEx(
            pupil_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        )
        pupil_mask = cv2.morphologyEx(
            pupil_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )

        p_contours, _ = cv2.findContours(
            pupil_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )

        local_prev_pupil = None
        if self.prev_pupil is not None:
            local_prev_pupil = self.prev_pupil - np.array([x, y], dtype=np.float32)

        pupil_contour = self._largest_reasonable_contour(
            p_contours,
            self.pupil_min_area,
            self.pupil_max_area,
            0.35,
            2.80,
            local_prev_pupil,
        )

        pupil_center = None
        pupil_radius = None   # 用于约束 glint 搜索范围
        ellipse = None
        confidence = 0.0
        if pupil_contour is not None and len(pupil_contour) >= 5:
            ellipse = cv2.fitEllipse(pupil_contour)
            (cx, cy), (axis_a, axis_b), angle = ellipse
            # 排除过细的睫毛/眼睑线条。
            if min(axis_a, axis_b) >= 7:
                pupil_center = (float(cx + x), float(cy + y))
                ellipse = (
                    (float(cx + x), float(cy + y)),
                    (float(axis_a), float(axis_b)),
                    float(angle),
                )
                pupil_radius = max(axis_a, axis_b) / 2.0
                area_p = cv2.contourArea(pupil_contour)
                confidence = min(1.0, area_p / 1000.0)

        # ================================================================
        # 2) 再检测角膜反射 CR（亮、小、接近圆形）
        #
        #    三重约束防止在多个高光点间跳变：
        #    ① 历史连续性（权重 4.0）：锁定后不轻易切换
        #    ② 距瞳孔距离：真 CR 必须在瞳孔边缘附近，远离的伪影大幅降权
        #    ③ 候选亮度：最亮的才是真角膜反射
        # ================================================================
        _, glint_mask = cv2.threshold(
            blur, self.glint_threshold, 255, cv2.THRESH_BINARY
        )
        glint_mask = cv2.morphologyEx(
            glint_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        g_contours, _ = cv2.findContours(
            glint_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        glint_center = None
        g_candidates = []
        for contour in g_contours:
            area = cv2.contourArea(contour)
            if not (self.glint_min_area <= area <= self.glint_max_area):
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter < 1e-6:
                continue
            circularity = 4.0 * np.pi * area / (perimeter * perimeter)
            if circularity < 0.22:
                continue
            m = cv2.moments(contour)
            if m["m00"] == 0:
                continue
            center = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]], dtype=np.float32)

            # --- 基础得分：面积 + 圆度 ---
            score = area + 30.0 * circularity

            # --- 约束①：历史连续性（权重大幅提高，锁定后不轻易跳）---
            if self.prev_glint is not None:
                dist_to_prev = float(np.linalg.norm(
                    center - (self.prev_glint - np.array([x, y], dtype=np.float32))
                ))
                score -= 4.0 * dist_to_prev

            # --- 约束②：距瞳孔中心距离 ---
            # 真 CR 必须紧贴瞳孔边缘；超出 2×pupil_radius 的候选按超出量惩罚，
            # 不直接丢弃（防首帧瞳孔估计偏差导致误过滤）。
            if pupil_center is not None and pupil_radius is not None:
                local_pupil = np.array(
                    [pupil_center[0] - x, pupil_center[1] - y], dtype=np.float32
                )
                dist_to_pupil = float(np.linalg.norm(center - local_pupil))
                max_allowed = pupil_radius * 2.0
                if dist_to_pupil > max_allowed:
                    score -= 6.0 * (dist_to_pupil - max_allowed)

            # --- 约束③：候选区域平均亮度（最亮的才是真 CR）---
            mask_single = np.zeros_like(blur)
            cv2.drawContours(mask_single, [contour], -1, 255, -1)
            mean_brightness = float(cv2.mean(blur, mask=mask_single)[0])
            score += 0.5 * mean_brightness

            g_candidates.append((score, center))

        if g_candidates:
            _, gc = max(g_candidates, key=lambda item: item[0])
            glint_center = (float(gc[0] + x), float(gc[1] + y))

        # 更新历史（glint 历史必须在两者都确定后再更新）
        if pupil_center is not None:
            self.prev_pupil = np.array(pupil_center, dtype=np.float32)
        if glint_center is not None:
            self.prev_glint = np.array(glint_center, dtype=np.float32)

        # 把 ROI 掩码回填为原图尺寸，便于调试显示。
        full_pupil_mask = np.zeros((h0, w0), dtype=np.uint8)
        full_glint_mask = np.zeros((h0, w0), dtype=np.uint8)
        full_pupil_mask[y:y + h, x:x + w] = pupil_mask
        full_glint_mask[y:y + h, x:x + w] = glint_mask

        return Detection(
            pupil=pupil_center,
            glint=glint_center,
            pupil_ellipse=ellipse,
            pupil_mask=full_pupil_mask,
            glint_mask=full_glint_mask,
            confidence=confidence,
        )

    def update_pcr(self, det: Detection) -> Optional[np.ndarray]:
        if det.pupil is None or det.glint is None:
            return None

        p = np.array(det.pupil, dtype=np.float32)
        cr = np.array(det.glint, dtype=np.float32)
        vector = p - cr

        if self.smoothed_vector is not None:
            if np.linalg.norm(vector - self.smoothed_vector) > self.max_jump_px:
                # 检测异常跳变，通常是高光误识别、眨眼或睫毛遮挡。
                return None
            self.smoothed_vector = (
                self.ema_alpha * vector + (1.0 - self.ema_alpha) * self.smoothed_vector
            )
        else:
            self.smoothed_vector = vector.copy()

        return self.smoothed_vector.copy()

    @staticmethod
    def _features(vectors: np.ndarray) -> np.ndarray:
        vx = vectors[:, 0]
        vy = vectors[:, 1]
        return np.column_stack([vx, vy, vx * vx, vx * vy, vy * vy, np.ones_like(vx)])

    def fit_calibration(self) -> bool:
        if len(self.calib_vectors) < 5:
            print("[PCR] 标定点不足，至少需要 5 个有效点。")
            return False

        vectors = np.asarray(self.calib_vectors, dtype=np.float64)
        points = np.asarray(self.calib_screen_pts, dtype=np.float64)
        a = self._features(vectors)

        # 最小二乘拟合：A @ M ≈ screen_points
        matrix, residuals, rank, _ = np.linalg.lstsq(a, points, rcond=None)
        if rank < min(a.shape):
            print("[PCR] 标定矩阵秩不足，请重新标定并让视线覆盖更大区域。")
            return False

        predicted = a @ matrix
        rms = float(np.sqrt(np.mean(np.sum((predicted - points) ** 2, axis=1))))
        self.map_matrix = matrix
        print(f"[PCR] 标定成功：{len(vectors)} 点，拟合 RMS 误差约 {rms:.1f} px。")
        self.save_calibration()
        return True

    def vector_to_screen(self, vector: Optional[np.ndarray]) -> Optional[Tuple[int, int]]:
        if vector is None or self.map_matrix is None:
            return None
        feat = self._features(vector.reshape(1, 2).astype(np.float64))
        point = feat @ self.map_matrix
        gx, gy = point[0]
        gx = int(np.clip(round(gx), 0, self.screen_w - 1))
        gy = int(np.clip(round(gy), 0, self.screen_h - 1))
        return gx, gy

    def save_calibration(self, path: str = CALIBRATION_FILE) -> None:
        if self.map_matrix is None:
            print("[PCR] 当前没有可保存的标定。")
            return
        np.savez(
            path,
            matrix=self.map_matrix,
            screen_w=self.screen_w,
            screen_h=self.screen_h,
            roi=np.array(self.roi if self.roi is not None else [-1, -1, -1, -1]),
        )
        print(f"[PCR] 标定已保存：{Path(path).resolve()}")

    def load_calibration(self, path: str = CALIBRATION_FILE) -> bool:
        if not os.path.exists(path):
            print(f"[PCR] 找不到标定文件：{Path(path).resolve()}")
            return False
        data = np.load(path, allow_pickle=False)
        self.map_matrix = data["matrix"]
        saved_roi = data.get("roi")
        if saved_roi is not None and np.all(saved_roi >= 0):
            self.roi = tuple(int(v) for v in saved_roi)
        print(f"[PCR] 已加载标定：{Path(path).resolve()}")
        return True

    def start_calibration(self) -> None:
        self.calibration_mode = True
        self.calib_index = 0
        self.calib_samples = []
        self.calib_vectors = []
        self.calib_screen_pts = []
        self.map_matrix = None
        cv2.setWindowProperty("P-CR Eye Tracker", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        print("[PCR] 进入 9 点标定。请注视绿色点，稳定后按空格采样。按 x 取消。")

    def stop_calibration(self) -> None:
        self.calibration_mode = False
        self.calib_samples = []
        cv2.setWindowProperty("P-CR Eye Tracker", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow("P-CR Eye Tracker", 960, 720)

    def capture_calibration_sample(self, vector: Optional[np.ndarray]) -> None:
        if not self.calibration_mode:
            return
        if vector is None:
            print("[PCR] 当前未检测到稳定 P-CR 向量，请调整眼睛/红外高光后再按空格。")
            return

        # 一次按空格采集最近稳定向量的复制；连续按多次允许人为观察稳定性。
        self.calib_samples.append(vector.copy())
        n = len(self.calib_samples)
        print(f"[PCR] 第 {self.calib_index + 1}/9 点已采样 {n}/{self.samples_per_point}。")

        if n < self.samples_per_point:
            return

        median_vector = np.median(np.asarray(self.calib_samples), axis=0)
        target = self.calib_targets[self.calib_index]
        self.calib_vectors.append(median_vector)
        self.calib_screen_pts.append(np.array(target, dtype=np.float64))
        print(
            f"[PCR] 第 {self.calib_index + 1}/9 点完成："
            f"P-CR=({median_vector[0]:.2f}, {median_vector[1]:.2f}) -> {target}"
        )
        self.calib_index += 1
        self.calib_samples = []

        if self.calib_index >= len(self.calib_targets):
            self.fit_calibration()
            self.stop_calibration()

    def _draw_preview(self, frame: np.ndarray, det: Detection, vector: Optional[np.ndarray]) -> np.ndarray:
        vis = frame.copy()
        if self.roi is not None:
            x, y, w, h = self.roi
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 180, 0), 1)

        if det.pupil_ellipse is not None:
            cv2.ellipse(vis, det.pupil_ellipse, (0, 255, 0), 2)
        if det.pupil is not None:
            px, py = (int(det.pupil[0]), int(det.pupil[1]))
            cv2.drawMarker(vis, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
        if det.glint is not None:
            gx, gy = (int(det.glint[0]), int(det.glint[1]))
            cv2.circle(vis, (gx, gy), 5, (0, 255, 255), 2)
        if det.pupil is not None and det.glint is not None:
            cv2.line(
                vis,
                (int(det.glint[0]), int(det.glint[1])),
                (int(det.pupil[0]), int(det.pupil[1])),
                (255, 0, 255),
                2,
            )

        gaze = self.vector_to_screen(vector)
        status = "P/CR OK" if vector is not None else "P/CR LOST"
        color = (0, 220, 0) if vector is not None else (0, 0, 255)
        cv2.putText(vis, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
        if vector is not None:
            cv2.putText(
                vis,
                f"PCR: ({vector[0]:.1f}, {vector[1]:.1f})",
                (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                1,
            )
        if gaze is not None:
            cv2.putText(
                vis,
                f"GAZE: ({gaze[0]}, {gaze[1]})",
                (12, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 0),
                1,
            )
        cv2.putText(
            vis,
            "r:ROI  c:calibrate  space:sample  s:save  l:load  q:quit",
            (12, vis.shape[0] - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 230, 230),
            1,
        )
        return vis

    def _calibration_canvas(self, preview: np.ndarray, vector: Optional[np.ndarray]) -> np.ndarray:
        canvas = np.zeros((self.screen_h, self.screen_w, 3), dtype=np.uint8)
        target = self.calib_targets[self.calib_index]
        cx, cy = int(target[0]), int(target[1])

        cv2.circle(canvas, (cx, cy), 20, (0, 130, 0), 2)
        cv2.circle(canvas, (cx, cy), 8, (0, 255, 0), -1)
        cv2.line(canvas, (cx - 32, cy), (cx + 32, cy), (0, 255, 0), 1)
        cv2.line(canvas, (cx, cy - 32), (cx, cy + 32), (0, 255, 0), 1)

        info = f"9-point calibration  {self.calib_index + 1}/9"
        sample_info = f"Stable PCR samples: {len(self.calib_samples)}/{self.samples_per_point}"
        cv2.putText(canvas, info, (40, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(canvas, sample_info, (40, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(
            canvas,
            "Look at the green target. Press SPACE repeatedly until the point is captured. Press X to cancel.",
            (40, self.screen_h - 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (210, 210, 210),
            1,
        )

        # 左上角显示检测预览，便于检查瞳孔和高光是否仍被识别。
        max_w = min(420, self.screen_w // 3)
        scale = max_w / preview.shape[1]
        p = cv2.resize(preview, (max_w, int(preview.shape[0] * scale)))
        canvas[120:120 + p.shape[0], 40:40 + p.shape[1]] = p
        return canvas

    def run(self) -> None:
        self.open()
        cv2.namedWindow("P-CR Eye Tracker", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("P-CR Eye Tracker", 960, 720)

        try:
            while True:
                assert self.cap is not None
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    print("[PCR] 读取摄像头帧失败。")
                    time.sleep(0.02)
                    continue

                det = self.detect(frame)
                vector = self.update_pcr(det)
                preview = self._draw_preview(frame, det, vector)

                if self.calibration_mode:
                    output = self._calibration_canvas(preview, vector)
                else:
                    output = preview

                cv2.imshow("P-CR Eye Tracker", output)

                gaze = self.vector_to_screen(vector)
                if self.stdout and gaze is not None and not self.calibration_mode:
                    now = time.monotonic()
                    if now - self.last_stdout_time >= 1.0 / 15.0:
                        print(json.dumps({"x": gaze[0], "y": gaze[1]}, ensure_ascii=False), flush=True)
                        self.last_stdout_time = now

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("r") and not self.calibration_mode:
                    selected = cv2.selectROI(
                        "P-CR Eye Tracker",
                        frame,
                        showCrosshair=True,
                        fromCenter=False,
                    )
                    if selected[2] > 0 and selected[3] > 0:
                        self.roi = tuple(int(v) for v in selected)
                        self.prev_pupil = None
                        self.prev_glint = None
                        self.smoothed_vector = None
                        print(f"[PCR] ROI 已设置：{self.roi}")
                elif key == ord("c") and not self.calibration_mode:
                    self.start_calibration()
                elif key == ord("x") and self.calibration_mode:
                    print("[PCR] 已取消标定。")
                    self.stop_calibration()
                elif key == ord(" ") and self.calibration_mode:
                    self.capture_calibration_sample(vector)
                elif key == ord("s") and not self.calibration_mode:
                    self.save_calibration()
                elif key == ord("l") and not self.calibration_mode:
                    self.load_calibration()
        finally:
            if self.cap is not None:
                self.cap.release()
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="K1 /dev/video20 P-CR 眼动追踪")
    parser.add_argument("--device", default="/dev/video20", help="V4L2 设备路径，默认 /dev/video20")
    parser.add_argument("--width", type=int, default=640, help="请求摄像头宽度，默认 640")
    parser.add_argument("--height", type=int, default=480, help="请求摄像头高度，默认 480")
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="在已标定状态下以 15 Hz 向标准输出写 JSON 坐标，便于与主程序管道对接",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        PCRTracker(
            device=args.device,
            width=args.width,
            height=args.height,
            stdout=args.stdout,
        ).run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"[PCR] 启动失败：{exc}", file=sys.stderr)
        sys.exit(1)