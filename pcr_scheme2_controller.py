# -*- coding: utf-8 -*-
"""
P-CR 方案二控制器：4 点标定的方向控制模式

与方案一（PCRUIController）的区别：
  - 标定点只有 4 个：中、左、右、顶
  - 不做位置→坐标的连续映射，而是把实时 P-CR 向量与 4 个标定向量
    做最近邻分类，得到"看哪个方向"
  - 交互语义：
        中  → 暂停焦点（死区，一个区间内都不动）
        左  → 逆时针旋转轮盘焦点（速度 config 可调）
        右  → 顺时针旋转轮盘焦点
        顶  → 持续注视一段时间触发确认（默认开启的眼动确认）
  - 旋转通过给 EyeWheel 喂"绕圆心旋转的虚拟凝视坐标"实现，
    不依赖 EyeWheel 内部新接口；确认调用 window.trigger_click()

对外暴露与方案一相同的方法名，使 main_window 的按键处理无需改动：
    start / stop / start_roi_selection
    start_wheel_calibration / capture_current_target / cancel_calibration
    is_calibrating（属性）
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
#  后台读帧线程（与方案一相同）
# ============================================================

class _FrameReader(threading.Thread):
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


# 方向常量
DIR_CENTER = 0
DIR_LEFT   = 1
DIR_RIGHT  = 2
DIR_TOP    = 3
DIR_NAMES  = {DIR_CENTER: "中(暂停)", DIR_LEFT: "左(逆时针)",
              DIR_RIGHT: "右(顺时针)", DIR_TOP: "顶(确认)"}


class PCRScheme2Controller(QObject):
    WHEEL_SIZE = 640

    def __init__(
        self,
        window,
        eye_window,
        device: str,
        width: int,
        height: int,
        mirror: bool,
        calibration_path: str,
        samples_per_point: int = 12,
        left_extra: float = 120.0,
        right_extra: float = 120.0,
        top_y: float = 0.0,
        center_margin: float = 1.25,
        rotate_speed: float = 1.2,
        confirm_hold: float = 1.2,
        confirm_cooldown: float = 1.5,
        gaze_callback: Optional[Callable[[float, float], None]] = None,
    ):
        super().__init__(window)
        self.window     = window
        self.eye_window = eye_window
        self.device     = device
        self.mirror     = mirror
        self.calibration_path  = Path(calibration_path)
        self.samples_per_point = max(4, int(samples_per_point))
        self.gaze_callback     = gaze_callback

        # 方向控制参数
        self.left_extra       = float(left_extra)
        self.right_extra      = float(right_extra)
        self.top_y            = float(top_y)
        self.center_margin    = float(center_margin)
        self.rotate_speed     = float(rotate_speed)      # 扇区/秒
        self.confirm_hold     = float(confirm_hold)      # 秒
        self.confirm_cooldown = float(confirm_cooldown)  # 秒

        self.tracker = PCRTracker(device=device, width=width, height=height, stdout=False)
        self.tracker.screen_w = self.WHEEL_SIZE
        self.tracker.screen_h = self.WHEEL_SIZE
        self.tracker.samples_per_point = self.samples_per_point

        self._loop_timer = QTimer(self)
        self._loop_timer.setSingleShot(True)
        self._loop_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._loop_timer.timeout.connect(self._tick)

        self.running     = False
        self.last_vector = None
        self._frame_reader: Optional[_FrameReader] = None

        # 标定：4 个方向的参考向量
        self.is_calibrating  = False
        self.calib_index     = 0
        self.capture_samples: list[np.ndarray] = []
        # 4 个方向的标定向量（顺序：中、左、右、顶）
        self.dir_vectors: list[Optional[np.ndarray]] = [None, None, None, None]
        self.calib_targets: list[tuple[float, float]] = []  # 4 个屏幕目标点（仅显示用）

        # 运行时旋转状态
        self._virtual_angle = 90.0     # 喂给 EyeWheel 的虚拟凝视角度（度，0=右，90=下）
        self._last_tick_time = time.time()

        # 确认计时
        self._top_hold_start: Optional[float] = None
        self._last_confirm_time = 0.0

        self.eye_window.set_roi_callback(self._on_roi_selected)
        self._load_existing_calibration()

    # ------------------------------------------------------------------
    #  4 个标定目标点（EyeWheel 局部坐标）
    # ------------------------------------------------------------------

    def _scheme2_targets(self, wheel) -> list[tuple[float, float]]:
        """
        返回 4 个标定目标点（顺序：中、左、右、顶）。
          中：轮盘圆心
          左：轮盘左缘再向左 left_extra
          右：轮盘右缘再向右 right_extra
          顶：UI 顶部（圆心 x，y = top_y）
        """
        cx, cy = float(wheel.cx), float(wheel.cy)
        r2     = float(wheel.r2)
        center = (cx, cy)
        left   = (cx - r2 - self.left_extra, cy)
        right  = (cx + r2 + self.right_extra, cy)
        top    = (cx, self.top_y)
        return [center, left, right, top]

    def _dir_hint(self, index: int) -> str:
        return {0: "中间(暂停)", 1: "左侧(逆时针)",
                2: "右侧(顺时针)", 3: "顶部(确认)"}.get(index, "?")

    # ------------------------------------------------------------------
    #  标定文件
    # ------------------------------------------------------------------

    def _load_existing_calibration(self) -> None:
        if not self.calibration_path.exists():
            self.window.on_pcr_status("方案二：未找到标定，按 C 开始 4 点方向标定", False)
            return
        try:
            data = np.load(self.calibration_path, allow_pickle=False)
            vecs = data["dir_vectors"]            # shape (4, 2)
            if vecs.shape == (4, 2) and not np.any(np.isnan(vecs)):
                self.dir_vectors = [vecs[i].astype(np.float64) for i in range(4)]
                saved_roi = data.get("roi")
                if saved_roi is not None and np.all(saved_roi >= 0):
                    self.tracker.roi = tuple(int(v) for v in saved_roi)
                self.window.on_pcr_status("方案二：已加载 4 点方向标定", True)
            else:
                self.window.on_pcr_status("方案二：标定文件无效，按 C 重新标定", False)
        except Exception as exc:
            self.window.on_pcr_status(f"方案二：标定加载失败（{exc}），按 C 重新标定", False)

    def _calibration_ready(self) -> bool:
        return all(v is not None for v in self.dir_vectors)

    # ------------------------------------------------------------------
    #  ROI 框选
    # ------------------------------------------------------------------

    def start_roi_selection(self) -> None:
        self.eye_window.start_roi_selection()
        msg = "请在视频流窗口拖动鼠标框选眼部区域…"
        self.window.on_pcr_status(msg, False)
        self.eye_window.set_status(msg, False)

    def _on_roi_selected(self, x: int, y: int, w: int, h: int) -> None:
        self.tracker.roi = (x, y, w, h)
        self.tracker.prev_pupil      = None
        self.tracker.prev_glint      = None
        self.tracker.smoothed_vector = None
        msg = f"ROI 已更新：{w}×{h} 偏移 ({x},{y})"
        print(f"[PCR-S2] {msg}")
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
        roi_w = min(320, aw)
        roi_h = min(320, ah)
        roi_x = max(0, aw - roi_w)
        roi_y = max(0, (ah - roi_h) // 2)
        if self.tracker.roi is None:
            self.tracker.roi = (roi_x, roi_y, roi_w, roi_h)

        self._frame_reader = _FrameReader(self.tracker.cap)
        self._frame_reader.start()

        self.running = True
        self._last_tick_time = time.time()
        self._loop_timer.start(0)

        actual_fps = getattr(self.tracker, "actual_fps", 30)
        msg = f"方案二已启动（方向控制，{actual_fps:.0f}fps，按 C 标定 / R 框选 ROI）"
        self.window.on_pcr_status(msg, True)
        self.eye_window.set_status(msg, True)

    def stop(self) -> None:
        self._loop_timer.stop()
        self.running = False
        if self._frame_reader is not None:
            self._frame_reader.stop()
            self._frame_reader.join(timeout=1.0)
            self._frame_reader = None
        if self.tracker.cap is not None:
            self.tracker.cap.release()
            self.tracker.cap = None

    # ------------------------------------------------------------------
    #  画面 → QImage
    # ------------------------------------------------------------------

    def _to_qimage(self, bgr: np.ndarray) -> QImage:
        if not bgr.flags["C_CONTIGUOUS"]:
            bgr = np.ascontiguousarray(bgr)
        h, w = bgr.shape[:2]
        return QImage(bgr.data, w, h, w * 3, QImage.Format.Format_BGR888).copy()

    def _annotate(self, frame, det, vector, direction: int) -> np.ndarray:
        vis = frame.copy()
        h_vis, w_vis = vis.shape[:2]
        if self.tracker.roi is not None:
            rx, ry, rw, rh = self.tracker.roi
            if rw < w_vis or rh < h_vis:
                cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (255, 180, 0), 1)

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

        ok = vector is not None
        cv2.putText(vis, "P/CR OK" if ok else "P/CR LOST",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                    (0, 220, 0) if ok else (0, 0, 255), 2)
        if vector is not None:
            cv2.putText(vis, f"V=({vector[0]:+.1f},{vector[1]:+.1f})",
                        (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        if self.is_calibrating:
            hint  = self._dir_hint(self.calib_index)
            n     = len(self.capture_samples)
            cv2.putText(vis, f"标定 {self.calib_index + 1}/4 [{hint}] {n}/{self.samples_per_point} 按空格",
                        (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1)
        elif direction >= 0:
            cv2.putText(vis, f"DIR={DIR_NAMES[direction]}",
                        (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        return vis

    # ------------------------------------------------------------------
    #  方向分类
    # ------------------------------------------------------------------

    def _classify_direction(self, vector: np.ndarray) -> int:
        """
        把当前向量与 4 个标定向量做最近邻分类。
        加入中点死区余量：若次近距离 / 中点距离 < center_margin，仍判为"中间"。
        """
        dists = []
        for i in range(4):
            ref = self.dir_vectors[i]
            if ref is None:
                dists.append(float("inf"))
            else:
                dists.append(float(np.linalg.norm(vector - ref)))

        nearest = int(np.argmin(dists))
        d_center = dists[DIR_CENTER]

        # 死区：当中点距离足够接近最近的非中点方向时，仍判暂停
        if nearest != DIR_CENTER and d_center != float("inf"):
            others = [dists[i] for i in (DIR_LEFT, DIR_RIGHT, DIR_TOP)]
            d_second = min(others)
            if d_second <= 1e-6:
                return nearest
            if d_center / d_second < self.center_margin:
                return DIR_CENTER
        return nearest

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

        now = time.time()
        dt  = now - self._last_tick_time
        self._last_tick_time = now

        direction = -1
        if (not self.is_calibrating
                and vector is not None
                and self._calibration_ready()):
            direction = self._classify_direction(vector)
            self._apply_direction(direction, dt)

        # 画面 → 视频流窗口
        vis = self._annotate(frame, det, vector, direction)
        self.eye_window.set_frame(self._to_qimage(vis))

        # 状态文字
        if vector is None:
            stext, sok = "方案二: LOST | 调整瞳孔/CR/ROI", False
        elif self.is_calibrating:
            hint = self._dir_hint(self.calib_index)
            stext = (f"方案二: 标定 {self.calib_index + 1}/4 [{hint}] | "
                     f"{len(self.capture_samples)}/{self.samples_per_point} | 按空格采样")
            sok = True
        elif not self._calibration_ready():
            stext, sok = "方案二: OK | 按 C 开始 4 点方向标定", False
        else:
            extra = ""
            if direction == DIR_TOP and self._top_hold_start is not None:
                held = now - self._top_hold_start
                extra = f" {held:.1f}/{self.confirm_hold:.1f}s"
            stext = f"方案二: OK | {DIR_NAMES.get(direction, '?')}{extra}"
            sok = True
        self.eye_window.set_status(stext, sok)

        self._loop_timer.start(0)

    def _apply_direction(self, direction: int, dt: float) -> None:
        """根据方向更新轮盘焦点 / 确认计时。"""
        wheel = self.window.eye_wheel

        # ---- 确认计时：只有持续看顶部才累计 ----
        if direction == DIR_TOP:
            if self._top_hold_start is None:
                self._top_hold_start = time.time()
            elif (time.time() - self._top_hold_start >= self.confirm_hold
                  and time.time() - self._last_confirm_time >= self.confirm_cooldown):
                self.window.trigger_click()
                self._last_confirm_time = time.time()
                self._top_hold_start = None  # 触发后重新计时
        else:
            self._top_hold_start = None

        # ---- 旋转：左逆时针 / 右顺时针 / 中暂停 ----
        if direction == DIR_LEFT:
            # 逆时针：角度减小
            self._virtual_angle -= self.rotate_speed * 45.0 * dt
        elif direction == DIR_RIGHT:
            # 顺时针：角度增大
            self._virtual_angle += self.rotate_speed * 45.0 * dt
        # 中间(暂停) / 顶部(确认) 都不旋转

        self._virtual_angle %= 360.0

        # 把虚拟角度转成 EyeWheel 局部坐标喂给它（落在主菜单环中点半径上）
        r_mid = (wheel.r1 + wheel.r2) / 2.0
        rad   = math.radians(self._virtual_angle - 90.0)  # -90 对齐 set_gaze 的角度基准
        gx = wheel.cx + r_mid * math.cos(rad)
        gy = wheel.cy + r_mid * math.sin(rad)
        self.window.set_gaze(gx, gy)
        if self.gaze_callback is not None:
            self.gaze_callback(gx, gy)

    # ------------------------------------------------------------------
    #  标定流程（4 点，手动空格采样）
    # ------------------------------------------------------------------

    def start_wheel_calibration(self) -> None:
        """方法名与方案一一致，便于 main_window 复用同一套按键。"""
        if not self.running:
            self.window.on_pcr_status("P-CR 摄像头尚未启动", False)
            return
        self.is_calibrating = True
        self.calib_index    = 0
        self.capture_samples = []
        self.dir_vectors    = [None, None, None, None]
        self.calib_targets  = self._scheme2_targets(self.window.eye_wheel)
        self.tracker.smoothed_vector = None
        self._show_target()
        msg = ("方案二标定 1/4（中→左→右→顶）："
               "注视目标点，稳定后按空格采样")
        self.window.on_pcr_status(msg, False)
        self.eye_window.set_status(msg, False)

    def _show_target(self) -> None:
        if not self.is_calibrating:
            return
        x, y = self.calib_targets[self.calib_index]
        self.window.eye_wheel.set_calib_target(x, y)

    def capture_current_target(self) -> None:
        """空格键：手动采样当前方向的 P-CR 向量。"""
        if not self.is_calibrating:
            return
        if self.last_vector is None:
            msg = "当前 P/CR LOST，不能采样"
            self.window.on_pcr_status(msg, False)
            self.eye_window.set_status(msg, False)
            return

        self.capture_samples.append(self.last_vector.copy())
        count = len(self.capture_samples)
        hint  = self._dir_hint(self.calib_index)
        msg = f"第 {self.calib_index + 1}/4 点（{hint}）：已采 {count}/{self.samples_per_point}"
        self.window.on_pcr_status(msg, True)
        self.eye_window.set_status(msg, True)

        if count >= self.samples_per_point:
            self._finish_one_target()

    def _finish_one_target(self) -> None:
        """当前方向采样够数，取 median 存为该方向参考向量，进入下一个。"""
        vec = np.median(np.asarray(self.capture_samples, dtype=np.float64), axis=0)
        self.dir_vectors[self.calib_index] = vec
        self.capture_samples = []
        self.calib_index    += 1

        if self.calib_index >= 4:
            self._finish_calibration()
        else:
            self.tracker.smoothed_vector = None
            self._show_target()
            hint = self._dir_hint(self.calib_index)
            msg = f"切换到第 {self.calib_index + 1}/4 点（{hint}），注视后按空格采样"
            self.window.on_pcr_status(msg, True)
            self.eye_window.set_status(msg, True)

    def _finish_calibration(self) -> None:
        self.is_calibrating = False
        self.window.eye_wheel.set_calib_target(None, None)

        if not self._calibration_ready():
            msg = "方案二标定失败：方向向量不完整，请重新标定"
            self.window.on_pcr_status(msg, False)
            self.eye_window.set_status(msg, False)
            return

        # 保存
        self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.calibration_path,
            dir_vectors=np.asarray(self.dir_vectors, dtype=np.float64),
            roi=np.array(self.tracker.roi if self.tracker.roi is not None
                         else [-1, -1, -1, -1]),
            scheme=np.array("scheme2"),
        )
        # 复位旋转/确认状态
        self._virtual_angle    = 90.0
        self._top_hold_start   = None
        self._last_confirm_time = 0.0
        msg = "方案二 4 点方向标定完成，已保存"
        self.window.on_pcr_status(msg, True)
        self.eye_window.set_status(msg, True)

    def cancel_calibration(self, message: str = "已取消方案二标定") -> None:
        self.is_calibrating  = False
        self.capture_samples = []
        self.window.eye_wheel.set_calib_target(None, None)
        self.window.on_pcr_status(message, False)
        self.eye_window.set_status(message, False)
