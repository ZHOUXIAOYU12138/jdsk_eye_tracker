# -*- coding: utf-8 -*-
"""
P-CR 眼动追踪的 Qt 集成控制器（v4 / 视频流分离 + ROI 框选）

修复/优化清单：
  Fix-1  ROI 右侧中央 320×320（初始值，可由 R 键覆盖）
  Fix-2  8 点标定（外圈一圈）
  Fix-3  采样稳定性逐帧校验
  Fix-4  cap.read() 后台线程
  Fix-5  双空格标定状态机
  Perf-1 Format_BGR888 省 cvtColor
  Perf-2 PreciseTimer + 无帧 1ms 等待
  Perf-3 独立 60fps 视线渲染定时器
  v4     eye_window 参数：帧/状态全部发到 EyeStreamWindow
  v4     R 键 ROI 框选：_on_roi_selected 更新 tracker.roi
"""

from __future__ import annotations

import math
import queue as _queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, QTimer, Qt
from PySide6.QtGui import QImage

from pcr_eye_tracker import PCRTracker


# ============================================================
#  Fix-4  后台读帧线程
# ============================================================

class _FrameReader(threading.Thread):
    """持续读帧，只保留最新一帧；主线程非阻塞取帧。"""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        super().__init__(daemon=True)
        self._cap = cap
        self._q: _queue.Queue = _queue.Queue(maxsize=1)
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            if self._q.full():
                try:
                    self._q.get_nowait()
                except _queue.Empty:
                    pass
            try:
                self._q.put_nowait(frame)
            except _queue.Full:
                pass

    def get_latest(self) -> tuple[bool, Optional[np.ndarray]]:
        try:
            return True, self._q.get_nowait()
        except _queue.Empty:
            return False, None

    def stop(self) -> None:
        self._stop_event.set()


# ============================================================
#  主控制器
# ============================================================

class PCRUIController(QObject):
    WHEEL_SIZE = 640

    def __init__(
        self,
        window,
        eye_window,                                         # EyeStreamWindow
        device: str,
        width: int,
        height: int,
        mirror: bool,
        calibration_path: str,
        legacy_calibration_path: str,
        samples_per_point: int = 24,
        gaze_callback: Optional[Callable[[float, float], None]] = None,
    ):
        super().__init__(window)
        self.window     = window        # 主窗口（EyeWheel、标定 UI）
        self.eye_window = eye_window    # 视频流细条窗口（帧/状态输出）
        self.device     = device
        self.mirror     = mirror
        self.calibration_path        = Path(calibration_path)
        self.legacy_calibration_path = Path(legacy_calibration_path)
        self.samples_per_point = max(8, int(samples_per_point))
        self.gaze_callback     = gaze_callback

        self.tracker = PCRTracker(device=device, width=width, height=height, stdout=False)
        self.tracker.screen_w          = self.WHEEL_SIZE
        self.tracker.screen_h          = self.WHEEL_SIZE
        self.tracker.samples_per_point = self.samples_per_point

        # Perf-2
        self._loop_timer = QTimer(self)
        self._loop_timer.setSingleShot(True)
        self._loop_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._loop_timer.timeout.connect(self._tick)

        # Perf-3：60fps 视线渲染
        self._gaze_render_timer = QTimer(self)
        self._gaze_render_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._gaze_render_timer.timeout.connect(self._gaze_render_tick)
        self._gaze_render_timer.start(16)

        self.running      = False
        self.last_vector  = None
        self._frame_reader: Optional[_FrameReader] = None

        # Perf-3：缓存吸附坐标
        self._last_snapped: Optional[tuple[float, float]] = None

        # 标定状态
        self.is_calibrating    = False
        self.capture_samples:  list[np.ndarray] = []
        self.calib_index  = 0
        self.calib_vectors: list[np.ndarray] = []
        self.calib_targets: list[tuple[float, float]] = []

        self._segment_snap_points: list[tuple[float, float]] = []

        # 注册视频流窗口的 ROI 框选回调
        self.eye_window.set_roi_callback(self._on_roi_selected)

        self._load_existing_calibration()

    # ------------------------------------------------------------------
    #  扇区吸附
    # ------------------------------------------------------------------

    def _build_snap_points(self) -> None:
        wheel  = self.window.eye_wheel
        r_mid  = (wheel.r1 + wheel.r2) / 2.0
        snap   = []
        for seg in wheel.MAIN_MENU:
            s, e = float(seg["s"]), float(seg["e"])
            mid  = (s + e) / 2.0 if s < e else ((s + e + 360) / 2.0) % 360
            rad  = math.radians(mid - 90.0)
            snap.append((
                wheel.cx + r_mid * math.cos(rad),
                wheel.cy + r_mid * math.sin(rad),
            ))
        self._segment_snap_points = snap

    def _snap_to_segment(self, x: float, y: float) -> tuple[float, float]:
        if not self._segment_snap_points:
            return x, y
        wheel = self.window.eye_wheel
        angle = (math.degrees(math.atan2(y - wheel.cy, x - wheel.cx)) + 90) % 360
        for i, seg in enumerate(wheel.MAIN_MENU):
            s, e = float(seg["s"]), float(seg["e"])
            if (s < e and s <= angle < e) or (s >= e and (angle >= s or angle < e)):
                return self._segment_snap_points[i]
        best_i = int(np.argmin([
            math.hypot(x - px, y - py) for px, py in self._segment_snap_points
        ]))
        return self._segment_snap_points[best_i]

    # ------------------------------------------------------------------
    #  8 点标定目标（外圈一圈，每段中心正外侧）
    # ------------------------------------------------------------------

    @staticmethod
    def _wheel_targets(wheel) -> list[tuple[float, float]]:
        targets: list[tuple[float, float]] = []
        for seg in wheel.MAIN_MENU:
            s, e = float(seg["s"]), float(seg["e"])
            mid  = (s + e) / 2.0 if s < e else ((s + e + 360) / 2.0) % 360
            rad  = math.radians(mid - 90.0)
            targets.append((wheel.cx + (wheel.r2 + 12) * math.cos(rad),
                             wheel.cy + (wheel.r2 + 12) * math.sin(rad)))
        return targets  # 8 点（外圈一圈）

    def _target_hint(self, index: int) -> str:
        return f"外圈第 {index + 1} 点"

    # ------------------------------------------------------------------
    #  标定文件加载
    # ------------------------------------------------------------------

    def _load_existing_calibration(self) -> None:
        loaded = False
        if self.calibration_path.exists():
            loaded = self.tracker.load_calibration(str(self.calibration_path))
            if loaded:
                self._build_snap_points()
                self.window.on_pcr_status("已加载轮盘 P-CR 标定", True)
        if not loaded and self.legacy_calibration_path.exists():
            loaded = self.tracker.load_calibration(str(self.legacy_calibration_path))
            if loaded:
                self._build_snap_points()
                self.window.on_pcr_status("已载入旧 P-CR 参数；按 C 重新进行轮盘分区校准", False)

    # ------------------------------------------------------------------
    #  ROI 框选（R 键 → 主窗口 → 此处 → 视频流窗口）
    # ------------------------------------------------------------------

    def start_roi_selection(self) -> None:
        """由主窗口 R 键事件过滤器调用，通知视频流窗口进入框选模式。"""
        self.eye_window.start_roi_selection()
        msg = "请在视频流窗口拖动鼠标框选眼部区域…"
        self.window.on_pcr_status(msg, False)
        self.eye_window.set_status(msg, False)

    def _on_roi_selected(self, x: int, y: int, w: int, h: int) -> None:
        """
        视频流窗口框选完成回调。
        坐标已由 _VideoLabel 换算为原始帧像素坐标。
        """
        self.tracker.roi = (x, y, w, h)
        # 重置平滑历史（新 ROI 下前帧位置无意义）
        self.tracker.prev_pupil      = None
        self.tracker.prev_glint      = None
        self.tracker.smoothed_vector = None
        self.tracker._frame_buf.clear()
        msg = f"ROI 已更新：{w}×{h} 偏移 ({x},{y})"
        print(f"[PCR] {msg}")
        self.window.on_pcr_status(msg, True)
        self.eye_window.set_status(msg, True)

    # ------------------------------------------------------------------
    #  启停
    # ------------------------------------------------------------------

    def start(self) -> None:
        try:
            self.tracker.open()
        except Exception as exc:
            self.window.on_pcr_status(f"P-CR 摄像头启动失败：{exc}", False)
            return

        aw = getattr(self.tracker, "actual_width",  self.tracker.width)
        ah = getattr(self.tracker, "actual_height", self.tracker.height)

        # Fix-1：初始 ROI = 右侧中央 320×320（用户可按 R 覆盖）
        roi_w = min(320, aw)
        roi_h = min(320, ah)
        roi_x = max(0, aw - roi_w)
        roi_y = max(0, (ah - roi_h) // 2)
        self.tracker.roi = (roi_x, roi_y, roi_w, roi_h)
        print(f"[PCR] 初始 ROI：右侧中央 {roi_w}×{roi_h} 偏移 ({roi_x},{roi_y})，可按 R 重新框选")

        # Fix-4
        self._frame_reader = _FrameReader(self.tracker.cap)
        self._frame_reader.start()
        print("[PCR] 后台读帧线程已启动")

        self.running = True
        self._loop_timer.start(0)
        actual_fps = getattr(self.tracker, "actual_fps", 30)
        msg = f"P-CR 已启动（ROI {roi_w}×{roi_h}，{actual_fps:.0f}fps，按 R 框选 ROI）"
        self.window.on_pcr_status(msg, True)
        self.eye_window.set_status(msg, True)

    def stop(self) -> None:
        self._loop_timer.stop()
        self._gaze_render_timer.stop()
        self.running = False
        if self._frame_reader is not None:
            self._frame_reader.stop()
            self._frame_reader.join(timeout=1.0)
            self._frame_reader = None
        if self.tracker.cap is not None:
            self.tracker.cap.release()
            self.tracker.cap = None

    # ------------------------------------------------------------------
    #  P-CR 向量 → 轮盘坐标
    # ------------------------------------------------------------------

    def _map_vector(self, vector) -> Optional[tuple[int, int]]:
        return self.tracker.vector_to_screen(vector)

    # ------------------------------------------------------------------
    #  Perf-1  BGR→QImage（跳过 cvtColor）
    # ------------------------------------------------------------------

    def _to_qimage(self, bgr: np.ndarray) -> QImage:
        if not bgr.flags["C_CONTIGUOUS"]:
            bgr = np.ascontiguousarray(bgr)
        h, w = bgr.shape[:2]
        return QImage(bgr.data, w, h, w * 3, QImage.Format.Format_BGR888).copy()

    # ------------------------------------------------------------------
    #  调试画面标注
    # ------------------------------------------------------------------

    def _annotate(self, frame, det, vector, raw_gaze, snapped_seg_name: str) -> np.ndarray:
        vis = frame.copy()
        h_vis, w_vis = vis.shape[:2]

        if self.tracker.roi is not None:
            rx, ry, rw, rh = self.tracker.roi
            if rw < w_vis or rh < h_vis:
                cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (255, 180, 0), 1)

        cv2.putText(vis, f"{w_vis}x{h_vis}",
                    (10, h_vis - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        if det.pupil_ellipse is not None:
            cv2.ellipse(vis, det.pupil_ellipse, (0, 255, 0), 2)
        if det.pupil is not None:
            cv2.drawMarker(vis, (int(det.pupil[0]), int(det.pupil[1])),
                           (0, 255, 0), cv2.MARKER_CROSS, 15, 2)
        if det.glint is not None:
            cv2.circle(vis, (int(det.glint[0]), int(det.glint[1])), 5, (0, 255, 255), 2)
        if det.pupil is not None and det.glint is not None:
            cv2.arrowedLine(vis,
                            (int(det.glint[0]), int(det.glint[1])),
                            (int(det.pupil[0]),  int(det.pupil[1])),
                            (255, 0, 255), 2, tipLength=0.32)

        n_targets = len(self.calib_targets) if self.calib_targets else 8
        ok        = vector is not None
        cv2.putText(vis, "P/CR OK" if ok else "P/CR LOST",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                    (0, 220, 0) if ok else (0, 0, 255), 2)
        if vector is not None:
            cv2.putText(vis, f"V=({vector[0]:+.1f},{vector[1]:+.1f})",
                        (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        if raw_gaze is not None:
            cv2.putText(vis, f"RAW=({raw_gaze[0]},{raw_gaze[1]})",
                        (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        if snapped_seg_name:
            cv2.putText(vis, f"SEG={snapped_seg_name}",
                        (10, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)

        if self.is_calibrating:
            hint    = self._target_hint(self.calib_index)
            idx_str = f"{self.calib_index + 1}/{n_targets} [{hint}]"
            msg   = f"{idx_str}  {len(self.capture_samples)}/{self.samples_per_point}  按空格采样"
            color = (0, 255, 255)
            cv2.putText(vis, msg, (10, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
        return vis

    # ------------------------------------------------------------------
    #  Perf-3  60fps 视线渲染
    # ------------------------------------------------------------------

    def _gaze_render_tick(self) -> None:
        if not self.running or self.is_calibrating or self._last_snapped is None:
            return
        sx, sy = self._last_snapped
        self.window.set_gaze(sx, sy)
        if self.gaze_callback is not None:
            self.gaze_callback(sx, sy)

    # ------------------------------------------------------------------
    #  主循环
    # ------------------------------------------------------------------

    def _tick(self) -> None:
        if not self.running or self.tracker.cap is None:
            return
        if self._frame_reader is None:
            self._loop_timer.start(10)
            return
        ok, frame = self._frame_reader.get_latest()
        if not ok or frame is None:
            self._loop_timer.start(1)
            return

        if self.mirror:
            frame = cv2.flip(frame, 1)

        det    = self.tracker.detect(frame)
        vector = self.tracker.update_pcr(det)
        self.last_vector = vector

        # 采样由空格键手动触发，_tick 不做自动采集

        # 坐标映射 + 扇区吸附
        raw_gaze     = self._map_vector(vector)
        snapped_name = ""
        if raw_gaze is not None and not self.is_calibrating:
            sx, sy = self._snap_to_segment(float(raw_gaze[0]), float(raw_gaze[1]))
            self._last_snapped = (sx, sy)
            wheel = self.window.eye_wheel
            angle = (math.degrees(math.atan2(sy - wheel.cy, sx - wheel.cx)) + 90) % 360
            for seg in wheel.MAIN_MENU:
                s, e = float(seg["s"]), float(seg["e"])
                if (s < e and s <= angle < e) or (s >= e and (angle >= s or angle < e)):
                    snapped_name = seg["lbl"]
                    break

        # 画面 → EyeStreamWindow
        vis = self._annotate(frame, det, vector, raw_gaze, snapped_name)
        self.eye_window.set_frame(self._to_qimage(vis))

        # 状态 → EyeStreamWindow
        n_targets = len(self.calib_targets) if self.calib_targets else 8
        if vector is None:
            status_text, status_ok = "P-CR: LOST | 调整瞳孔/CR/ROI | 可按 R 重新框选", False
        elif self.is_calibrating:
            hint    = self._target_hint(self.calib_index)
            idx_str = f"{self.calib_index + 1}/{n_targets} [{hint}]"
            status_text = (f"P-CR: OK | {idx_str} | "
                           f"{len(self.capture_samples)}/{self.samples_per_point} | 按空格采样")
            status_ok = True
        elif self.tracker.map_matrix is None:
            status_text, status_ok = "P-CR: OK | 按 C 开始轮盘分区校准", False
        else:
            status_text, status_ok = f"P-CR: OK | 已吸附 → {snapped_name}", True

        self.eye_window.set_status(status_text, status_ok)
        self._loop_timer.start(0)

    # ------------------------------------------------------------------
    #  Fix-5 标定流程（双空格状态机）
    # ------------------------------------------------------------------

    def start_wheel_calibration(self) -> None:
        if not self.running:
            self.window.on_pcr_status("P-CR 摄像头尚未启动", False)
            return
        self.is_calibrating     = True
        self.capture_samples    = []
        self.calib_index        = 0
        self.calib_vectors      = []
        self.calib_targets      = self._wheel_targets(self.window.eye_wheel)
        self._last_snapped      = None
        self.tracker.map_matrix = None
        self.tracker.smoothed_vector = None
        self._show_target()
        n   = len(self.calib_targets)
        msg = (f"轮盘校准（共 {n} 点）"
               "：注视黄点，每次稳定后按空格采样")
        self.window.on_pcr_status(msg, False)
        self.eye_window.set_status(msg, False)

    def _show_target(self) -> None:
        if not self.is_calibrating:
            return
        x, y = self.calib_targets[self.calib_index]
        self.window.eye_wheel.set_calib_target(x, y)

    def capture_current_target(self) -> None:
        """
        空格键：手动采样当前向量。

        每按一次空格记录 1 个 P-CR 向量。
        达到 samples_per_point 后自动取 median、完成当前点、切换到下一个黄点。
        用户自己控制节奏，眼睛不稳时不按，天然过滤抖动。
        """
        if not self.is_calibrating:
            return
        if self.last_vector is None:
            msg = "当前 P/CR LOST，不能采样"
            self.window.on_pcr_status(msg, False)
            self.eye_window.set_status(msg, False)
            return

        self.capture_samples.append(self.last_vector.copy())
        n    = len(self.calib_targets)
        hint = self._target_hint(self.calib_index)
        count = len(self.capture_samples)
        msg = f"第 {self.calib_index + 1}/{n} 点（{hint}）：已采 {count}/{self.samples_per_point}"
        self.window.on_pcr_status(msg, True)
        self.eye_window.set_status(msg, True)

        if count >= self.samples_per_point:
            self._finish_one_target()

    def _finish_one_target(self) -> None:
        """当前标定点采样够数，取 median 写入，切换到下一个黄点。"""
        vector = np.median(np.asarray(self.capture_samples, dtype=np.float64), axis=0)
        self.calib_vectors.append(vector)
        self.tracker.calib_vectors    = self.calib_vectors
        self.tracker.calib_screen_pts = [
            np.asarray(p, dtype=np.float64)
            for p in self.calib_targets[:len(self.calib_vectors)]
        ]
        self.capture_samples = []
        self.calib_index    += 1

        if self.calib_index >= len(self.calib_targets):
            self._finish_calibration()
        else:
            self.tracker.smoothed_vector = None
            self._show_target()
            n    = len(self.calib_targets)
            hint = self._target_hint(self.calib_index)
            msg  = (f"黄点已切换至第 {self.calib_index + 1}/{n} 点（{hint}）"
                    "，注视后按空格采样")
            self.window.on_pcr_status(msg, True)
            self.eye_window.set_status(msg, True)

    def _finish_calibration(self) -> None:
        self.tracker.calib_vectors    = list(self.calib_vectors)
        self.tracker.calib_screen_pts = [
            np.asarray(p, dtype=np.float64) for p in self.calib_targets
        ]
        ok = self.tracker.fit_calibration()
        if not ok:
            self.cancel_calibration("校准失败：有效点分布不足，请重新校准")
            return
        self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.calibration_path,
            matrix=self.tracker.map_matrix,
            screen_w=self.WHEEL_SIZE,
            screen_h=self.WHEEL_SIZE,
            roi=np.array(
                self.tracker.roi if self.tracker.roi is not None else [-1, -1, -1, -1]
            ),
            target_space=np.array("eye_wheel"),
        )
        self._build_snap_points()
        self.is_calibrating = False
        self.window.eye_wheel.set_calib_target(None, None)
        msg = "轮盘 P-CR 标定完成，已保存"
        self.window.on_pcr_status(msg, True)
        self.eye_window.set_status(msg, True)

    def cancel_calibration(self, message: str = "已取消 P-CR 轮盘校准") -> None:
        self.is_calibrating  = False
        self.capture_samples = []
        self._last_snapped   = None
        self.window.eye_wheel.set_calib_target(None, None)
        self.window.on_pcr_status(message, False)
        self.eye_window.set_status(message, False)