# -*- coding: utf-8 -*-
"""
Neural Gaze 控制器 — 基于 YuNet + L2CS-Net ONNX 的眼动追踪

与 PCRUIController 接口兼容，可在 config.py 中通过 PCR_SCHEME="nn_gaze" 切换。

性能设计（K1 实测基准，不得退化）：
  · FaceDet: 320×240 缩图 + skip-3 → ~20ms 均值
  · GazeNet: SpaceMIT EP 4线程 + IO Binding → ~500ms/帧
  · UI: 主线程零阻塞，30fps 流畅
  · 校准: 使用 UI 的 8 点校准点位，smoother 值 30fps 填充 buffer
"""

from __future__ import annotations

import math
import os
import threading
import time
import queue as _queue
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, QTimer, Qt
from PySide6.QtGui import QImage

# ── 环境变量（在 import onnxruntime 前设置）─────────────────────────
os.environ.setdefault("OMP_NUM_THREADS",  "8")
os.environ.setdefault("OMP_WAIT_POLICY",  "ACTIVE")
os.environ.setdefault("KMP_BLOCKTIME",    "1")

HERE      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")


# ====================================================================
#  GazeNet — ONNX 注视回归（SpaceMIT EP / CPU）
# ====================================================================

class _GazeNet:
    def __init__(self, model_path: str, input_size: int = 448):
        import onnxruntime as ort

        use_spacemit = False
        try:
            import spacemit_ort          # noqa
            use_spacemit = True
        except ImportError:
            pass

        if use_spacemit:
            providers      = ["SpaceMITExecutionProvider", "CPUExecutionProvider"]
            intra_threads  = 4
        else:
            providers      = ["CPUExecutionProvider"]
            intra_threads  = 8

        # 动态 input shape 重写（需要 pip install onnx）
        orig = self._probe_shape(model_path)
        if input_size != orig[0] or input_size != orig[1]:
            model_path = self._make_dynamic(model_path, input_size)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry("session.set_denormal_as_zero", "1")
        for k, v in [("session.intra_op.allow_spinning", "1"),
                     ("session.inter_op.allow_spinning", "1")]:
            try:
                opts.add_session_config_entry(k, v)
            except Exception:
                pass

        self.sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size       = (input_size, input_size)
        self.out_names  = [o.name for o in self.sess.get_outputs()]

        self.bins     = 90
        self.binwidth = 4
        self.offset   = 180
        self.idx_arr  = np.arange(self.bins, dtype=np.float32)
        self.mean     = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std      = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        H = W = input_size
        self._img_buf = np.empty((H, W, 3), dtype=np.float32)
        self._chw_buf = np.empty((1, 3, H, W), dtype=np.float32)
        self._io      = self.sess.io_binding()

        # warm-up
        dummy = np.zeros((1, 3, H, W), dtype=np.float32)
        self._io.bind_cpu_input(self.input_name, dummy)
        for n in self.out_names:
            self._io.bind_output(n)
        self.sess.run_with_iobinding(self._io)

    def estimate(self, face_bgr: np.ndarray) -> tuple[float, float]:
        rgb     = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.size)
        np.multiply(resized, 1.0 / 255.0, out=self._img_buf, casting="unsafe")
        self._img_buf -= self.mean
        self._img_buf /= self.std
        np.copyto(self._chw_buf[0], self._img_buf.transpose(2, 0, 1))

        self._io.bind_cpu_input(self.input_name, self._chw_buf)
        for n in self.out_names:
            self._io.bind_output(n)
        self.sess.run_with_iobinding(self._io)
        out = [v.numpy() for v in self._io.get_outputs()]

        def softmax(x):
            e = np.exp(x - x.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)

        yaw   = float(np.dot(softmax(out[0])[0], self.idx_arr) * self.binwidth - self.offset)
        pitch = float(np.dot(softmax(out[1])[0], self.idx_arr) * self.binwidth - self.offset)
        return yaw, pitch

    @staticmethod
    def _probe_shape(path):
        try:
            import onnx
            m   = onnx.load(path)
            dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
            return (dims[2], dims[3]) if len(dims) == 4 else (448, 448)
        except Exception:
            return (448, 448)

    @staticmethod
    def _make_dynamic(path, size):
        try:
            import onnx
            from onnx import numpy_helper
        except ImportError:
            return path
        base = os.path.splitext(path)[0]
        out  = f"{base}_dynamic_{size}.onnx"
        if os.path.exists(out):
            return out
        m = onnx.load(path)
        for i, dim in enumerate(m.graph.input[0].type.tensor_type.shape.dim):
            if i in (2, 3):
                dim.ClearField("dim_value")
                dim.dim_param = "height" if i == 2 else "width"
        for init in m.graph.initializer:
            arr = numpy_helper.to_array(init)
            if arr.dtype in (np.int64,) and arr.ndim == 1 and len(arr) == 4:
                if arr[2] == arr[3] and arr[2] > 0:
                    new = arr.copy(); new[2] = new[3] = size
                    init.CopyFrom(numpy_helper.from_array(new, name=init.name))
        onnx.save(m, out)
        return out


# ====================================================================
#  FaceDet — YuNet 320×240 缩图检测
# ====================================================================

class _FaceDet:
    DET_W, DET_H = 320, 240

    def __init__(self, yunet_path: str):
        self.det = cv2.FaceDetectorYN.create(
            yunet_path, "", (self.DET_W, self.DET_H),
            score_threshold=0.5, nms_threshold=0.3, top_k=5)

    def detect(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.DET_W, self.DET_H))
        self.det.setInputSize((self.DET_W, self.DET_H))
        _, faces = self.det.detect(small)
        if faces is None or len(faces) == 0:
            return None
        f = faces[0]
        sx, sy = w / self.DET_W, h / self.DET_H
        x, y_  = int(f[0] * sx), int(f[1] * sy)
        bw, bh = int(f[2] * sx), int(f[3] * sy)
        pad = int(bw * 0.15)
        return (max(0, x - pad), max(0, y_ - pad),
                min(w, x + bw + pad), min(h, y_ + bh + pad))


# ====================================================================
#  FaceDetWorker — Skip-3 + 缩图（独立线程）
# ====================================================================

class _FaceDetWorker(threading.Thread):
    SKIP_N = 3

    def __init__(self, facedet: _FaceDet):
        super().__init__(daemon=True, name="NNFaceDet")
        self.facedet   = facedet
        self._frame_q  = _queue.Queue(maxsize=1)
        self._lock     = threading.Lock()
        self._result   = None
        self._stop     = threading.Event()
        self._lat_buf  = deque(maxlen=60)
        self._seq      = 0
        self._frame_i  = 0
        self._last_box = None

    def push_frame(self, frame):
        try:
            if self._frame_q.full():
                self._frame_q.get_nowait()
            self._frame_q.put_nowait(frame)
        except _queue.Full:
            pass

    def get_result(self):
        with self._lock:
            return self._result

    @property
    def latency_ms(self):
        return 1000 * np.mean(self._lat_buf) if self._lat_buf else 0.0

    def stop(self):
        self._stop.set()

    def run(self):
        while not self._stop.is_set():
            try:
                frame = self._frame_q.get(timeout=0.05)
            except _queue.Empty:
                continue
            self._frame_i += 1
            t0 = time.perf_counter()
            if self._frame_i % self.SKIP_N == 1 or self._last_box is None:
                self._last_box = self.facedet.detect(frame)
            self._lat_buf.append(time.perf_counter() - t0)
            crop = None
            box  = self._last_box
            if box is not None:
                x1, y1, x2, y2 = box
                crop = frame[y1:y2, x1:x2].copy()
            with self._lock:
                self._seq += 1
                self._result = {"box": box, "crop": crop, "frame": frame, "seq": self._seq}


# ====================================================================
#  GazeWorker — ONNX 推理（独立线程）
# ====================================================================

class _GazeWorker(threading.Thread):
    def __init__(self, gazenet: _GazeNet, face_worker: _FaceDetWorker):
        super().__init__(daemon=True, name="NNGazeNet")
        self.gazenet     = gazenet
        self.face_worker = face_worker
        self._lock       = threading.Lock()
        self._yaw        = 0.0
        self._pitch      = 0.0
        self._gaze_seq   = 0
        self._lat_buf    = deque(maxlen=60)
        self._stop       = threading.Event()

    def get_result(self):
        with self._lock:
            return self._yaw, self._pitch, self._gaze_seq

    @property
    def latency_ms(self):
        return 1000 * np.mean(self._lat_buf) if self._lat_buf else 0.0

    def stop(self):
        self._stop.set()

    def run(self):
        last_seq = -1
        while not self._stop.is_set():
            res = self.face_worker.get_result()
            if res is None or res.get("crop") is None:
                time.sleep(0.002)
                continue
            seq = res.get("seq", 0)
            if seq == last_seq:
                time.sleep(0.002)
                continue
            last_seq = seq
            crop = res["crop"]
            t0 = time.perf_counter()
            try:
                yaw, pitch = self.gazenet.estimate(crop)
            except Exception:
                continue
            self._lat_buf.append(time.perf_counter() - t0)
            with self._lock:
                self._yaw     = -yaw    # 镜像翻转
                self._pitch   = pitch
                self._gaze_seq += 1


# ====================================================================
#  Smoother（EMA + median）
# ====================================================================

class _Smoother:
    def __init__(self, alpha=0.4, win=5):
        self.alpha = alpha
        self.yh = deque(maxlen=win)
        self.ph = deque(maxlen=win)
        self.y = self.p = None

    def update(self, yaw, pitch):
        self.yh.append(yaw); self.ph.append(pitch)
        my = float(np.median(self.yh))
        mp = float(np.median(self.ph))
        if self.y is None:
            self.y, self.p = my, mp
        else:
            self.y = self.alpha * my + (1 - self.alpha) * self.y
            self.p = self.alpha * mp + (1 - self.alpha) * self.p
        return self.y, self.p


# ====================================================================
#  NNGazeController — 主控制器（与 PCRUIController 接口兼容）
# ====================================================================

class NNGazeController(QObject):
    WHEEL_SIZE = 640

    def __init__(
        self,
        window,
        eye_window=None,           # None = 不使用弹窗，视频流显示在主窗口 cam_panel
        device: str = "/dev/video20",
        width: int  = 640,
        height: int = 480,
        mirror: bool = True,
        gaze_model: str = "fast",
        input_size: int = 448,
        calibration_path: str = "eye/nn_gaze_calibration.npz",
        samples_per_point: int = 12,
        gaze_callback: Optional[Callable[[float, float], None]] = None,
    ):
        super().__init__(window)
        self.window          = window
        self.eye_window      = eye_window   # 可为 None
        self.device          = device
        self.mirror          = mirror
        self.gaze_model_key  = gaze_model
        self.input_size      = input_size
        self.calibration_path = Path(calibration_path)
        self.samples_per_point = max(4, int(samples_per_point))
        self.gaze_callback   = gaze_callback

        self.running         = False
        self.is_calibrating  = False
        self.calib_index     = 0
        self.calib_targets:  list[tuple[float, float]] = []
        self.calib_samples:  list[tuple[float, float]] = []
        self.calib_raw_centers: list[tuple[float, float]] = []

        # 注视状态
        self._smoother       = _Smoother(alpha=0.4, win=5)
        self._yaw            = 0.0
        self._pitch          = 0.0
        self._last_gaze_seq  = -1
        self._last_snapped:  Optional[tuple[float, float]] = None

        # 校准映射：多项式回归 (yaw,pitch) → (wheel_x, wheel_y)
        self._Wx: Optional[np.ndarray] = None
        self._Wy: Optional[np.ndarray] = None

        # 工作线程（延迟到 start() 再创建）
        self._cap:          Optional[cv2.VideoCapture] = None
        self._face_worker:  Optional[_FaceDetWorker]   = None
        self._gaze_worker:  Optional[_GazeWorker]      = None
        self._frame_reader: Optional[threading.Thread]  = None

        # 扇区吸附
        self._snap_points: list[tuple[float, float]] = []

        # QTimer
        self._tick_timer = QTimer(self)
        self._tick_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._tick_timer.timeout.connect(self._tick)

        self._gaze_timer = QTimer(self)
        self._gaze_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._gaze_timer.timeout.connect(self._gaze_render)
        self._gaze_timer.start(16)   # 60fps 视线渲染

        self._load_calibration()

    # ─── 内部辅助：状态通知 + 视频帧分发 ─────────────────────────

    def _notify_status(self, text: str, ok: bool) -> None:
        """向主窗口状态栏发送状态；若有弹窗则同时更新弹窗。"""
        self.window.on_pcr_status(text, ok)
        if self.eye_window is not None:
            self._notify_status(text, ok)

    def _send_frame(self, qimg) -> None:
        """将帧发送到视频区域：有弹窗时发弹窗，否则发主窗口 cam_panel。"""
        if self.eye_window is not None:
            self._send_frame(qimg)
        else:
            self.window.push_camera_qimage(qimg)

    # ─── 扇区吸附 ─────────────────────────────────────────────────

    def _build_snap_points(self):
        wheel  = self.window.eye_wheel
        r_mid  = (wheel.r1 + wheel.r2) / 2.0
        snap   = []
        for seg in wheel.MAIN_MENU:
            s, e = float(seg["s"]), float(seg["e"])
            mid  = (s + e) / 2.0 if s < e else ((s + e + 360) / 2.0) % 360
            rad  = math.radians(mid - 90.0)
            snap.append((wheel.cx + r_mid * math.cos(rad),
                         wheel.cy + r_mid * math.sin(rad)))
        self._snap_points = snap

    def _snap(self, x: float, y: float) -> tuple[float, float]:
        if not self._snap_points:
            return x, y
        wheel = self.window.eye_wheel
        angle = (math.degrees(math.atan2(y - wheel.cy, x - wheel.cx)) + 90) % 360
        for i, seg in enumerate(wheel.MAIN_MENU):
            s, e = float(seg["s"]), float(seg["e"])
            if (s < e and s <= angle < e) or (s >= e and (angle >= s or angle < e)):
                return self._snap_points[i]
        best = int(np.argmin([math.hypot(x - px, y - py) for px, py in self._snap_points]))
        return self._snap_points[best]

    # ─── 8 点校准目标（与 PCRUIController 一致）────────────────────

    @staticmethod
    def _wheel_targets(wheel) -> list[tuple[float, float]]:
        targets = []
        for seg in wheel.MAIN_MENU:
            s, e = float(seg["s"]), float(seg["e"])
            mid  = (s + e) / 2.0 if s < e else ((s + e + 360) / 2.0) % 360
            rad  = math.radians(mid - 90.0)
            targets.append((wheel.cx + (wheel.r2 + 12) * math.cos(rad),
                            wheel.cy + (wheel.r2 + 12) * math.sin(rad)))
        return targets

    # ─── 多项式映射 ───────────────────────────────────────────────

    @staticmethod
    def _poly_features(yaw, pitch):
        return np.array([1.0, yaw, pitch, yaw * yaw, yaw * pitch, pitch * pitch])

    def _fit_mapping(self, gaze_centers, screen_targets):
        A  = np.array([self._poly_features(y, p) for y, p in gaze_centers])
        bx = np.array([t[0] for t in screen_targets])
        by = np.array([t[1] for t in screen_targets])
        R  = 1e-3 * np.eye(A.shape[1])
        self._Wx = np.linalg.solve(A.T @ A + R, A.T @ bx)
        self._Wy = np.linalg.solve(A.T @ A + R, A.T @ by)

    def _predict(self, yaw, pitch) -> Optional[tuple[float, float]]:
        if self._Wx is None:
            return None
        f = self._poly_features(yaw, pitch)
        return float(f @ self._Wx), float(f @ self._Wy)

    # ─── 校准文件 ────────────────────────────────────────────────

    def _load_calibration(self):
        if not self.calibration_path.exists():
            return
        try:
            d = np.load(str(self.calibration_path), allow_pickle=True)
            self._Wx = d["Wx"]
            self._Wy = d["Wy"]
            self._build_snap_points()
            self.window.on_pcr_status("NN Gaze: 已加载校准", True)
        except Exception as e:
            print(f"[NNGaze] 加载校准失败: {e}")

    def _save_calibration(self):
        self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(self.calibration_path), Wx=self._Wx, Wy=self._Wy)

    # ─── 启停 ────────────────────────────────────────────────────

    def start(self):
        yunet_path = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
        gaze_models = {"accurate": "resnet34_gaze.onnx", "fast": "mobileone_s0_gaze.onnx"}
        gaze_path  = os.path.join(MODEL_DIR, gaze_models.get(self.gaze_model_key, "mobileone_s0_gaze.onnx"))

        for p, n in [(yunet_path, "YuNet"), (gaze_path, "GazeModel")]:
            if not os.path.exists(p):
                self.window.on_pcr_status(f"NN Gaze: {n} 不存在 {p}", False)
                return

        print("[NNGaze] 加载模型...")
        facedet = _FaceDet(yunet_path)
        gazenet = _GazeNet(gaze_path, input_size=self.input_size)
        print(f"[NNGaze] 模型加载完成 (EP: {gazenet.sess.get_providers()})")

        self._cap = cv2.VideoCapture(self.device)
        if not self._cap.isOpened():
            self.window.on_pcr_status(f"NN Gaze: 无法打开 {self.device}", False)
            return
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap.set(cv2.CAP_PROP_FPS, 30)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._face_worker = _FaceDetWorker(facedet)
        self._gaze_worker = _GazeWorker(gazenet, self._face_worker)
        self._face_worker.start()
        self._gaze_worker.start()

        self.running = True
        self._tick_timer.start(33)   # ~30fps

        ep = "SpaceMIT" if any("SpaceMIT" in str(p) for p in gazenet.sess.get_providers()) else "CPU"
        msg = f"NN Gaze 已启动 [{ep}] model={self.gaze_model_key}"
        self._notify_status(msg, True)
        print(f"[NNGaze] {msg}")

    def stop(self):
        self._tick_timer.stop()
        self._gaze_timer.stop()
        self.running = False
        if self._face_worker:
            self._face_worker.stop()
            self._face_worker.join(timeout=1)
        if self._gaze_worker:
            self._gaze_worker.stop()
            self._gaze_worker.join(timeout=1)
        if self._cap:
            self._cap.release()
            self._cap = None

    # ─── 主循环 tick（~30fps，零阻塞）────────────────────────────

    def _tick(self):
        if not self.running or self._cap is None:
            return

        ok, frame = self._cap.read()
        if not ok:
            return
        frame = cv2.flip(frame, 1) if self.mirror else frame

        self._face_worker.push_frame(frame)

        # 读最新 FaceDet 结果
        det_res = self._face_worker.get_result()
        face_box = det_res["box"] if det_res and det_res.get("box") else None

        # 读最新 GazeNet 结果（仅在新推理完成时更新 smoother）
        raw_yaw, raw_pitch, gaze_seq = self._gaze_worker.get_result()
        if face_box is not None and gaze_seq != self._last_gaze_seq:
            self._last_gaze_seq = gaze_seq
            self._yaw, self._pitch = self._smoother.update(raw_yaw, raw_pitch)

        # 校准 buffer 每 tick 都喂（30fps 填充，快速攒够样本）
        if face_box is not None:
            if self.is_calibrating:
                self.calib_samples.append((self._yaw, self._pitch))

        # 坐标映射 + 扇区吸附
        snapped_name = ""
        if face_box is not None and not self.is_calibrating:
            mapped = self._predict(self._yaw, self._pitch)
            if mapped is not None:
                sx, sy = self._snap(mapped[0], mapped[1])
                self._last_snapped = (sx, sy)
                wheel = self.window.eye_wheel
                angle = (math.degrees(math.atan2(sy - wheel.cy, sx - wheel.cx)) + 90) % 360
                for seg in wheel.MAIN_MENU:
                    s, e = float(seg["s"]), float(seg["e"])
                    if (s < e and s <= angle < e) or (s >= e and (angle >= s or angle < e)):
                        snapped_name = seg["lbl"]
                        break

        # 视频帧 → EyeStreamWindow
        vis = frame.copy()
        if face_box is not None:
            x1, y1, x2, y2 = face_box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

        face_ok = face_box is not None
        cv2.putText(vis, "FACE OK" if face_ok else "NO FACE",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 220, 0) if face_ok else (0, 0, 255), 2)
        if face_ok:
            cv2.putText(vis, f"yaw:{self._yaw:+.1f} pitch:{self._pitch:+.1f}",
                        (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if snapped_name:
            cv2.putText(vis, f"SEG={snapped_name}",
                        (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)

        # FPS 信息
        fdet_ms = self._face_worker.latency_ms
        gaze_ms = self._gaze_worker.latency_ms
        gaze_fps = 1000.0 / gaze_ms if gaze_ms > 0 else 0
        fdet_fps = 1000.0 / fdet_ms if fdet_ms > 0 else 0
        h_vis = vis.shape[0]
        cv2.putText(vis, f"Face:{fdet_fps:.0f}fps  Gaze:{gaze_fps:.1f}fps",
                    (10, h_vis - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        if self.is_calibrating:
            n = len(self.calib_targets)
            cv2.putText(vis, f"CALIB {self.calib_index+1}/{n}  "
                        f"{len(self.calib_samples)}/{self.samples_per_point}  SPACE",
                        (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        qimg = self._to_qimage(vis)
        self._send_frame(qimg)

        # 状态文字
        if not face_ok:
            st, ok_ = "NN Gaze: 未检测到人脸", False
        elif self.is_calibrating:
            st = (f"NN Gaze: 校准 {self.calib_index+1}/{len(self.calib_targets)} | "
                  f"{len(self.calib_samples)}/{self.samples_per_point} | 按空格采样")
            ok_ = True
        elif self._Wx is None:
            st, ok_ = "NN Gaze: 按 C 开始校准", False
        else:
            st, ok_ = f"NN Gaze: → {snapped_name}" if snapped_name else "NN Gaze: center", True

        self._notify_status(
            f"{st} | Face:{fdet_fps:.0f}fps Gaze:{gaze_fps:.1f}fps", ok_)

    # ─── 60fps 视线渲染 ───────────────────────────────────────────

    def _gaze_render(self):
        if not self.running or self.is_calibrating or self._last_snapped is None:
            return
        sx, sy = self._last_snapped
        self.window.set_gaze(sx, sy)
        if self.gaze_callback is not None:
            self.gaze_callback(sx, sy)

    # ─── 校准流程 ────────────────────────────────────────────────

    def start_wheel_calibration(self):
        if not self.running:
            self.window.on_pcr_status("NN Gaze 尚未启动", False)
            return
        self.is_calibrating  = True
        self.calib_index     = 0
        self.calib_samples   = []
        self.calib_raw_centers = []
        self.calib_targets   = self._wheel_targets(self.window.eye_wheel)
        self._last_snapped   = None
        self._Wx = self._Wy  = None
        self._show_target()
        n = len(self.calib_targets)
        msg = f"NN Gaze 校准（共 {n} 点）：注视黄点，稳定后按空格"
        self._notify_status(msg, False)

    def _show_target(self):
        if not self.is_calibrating:
            return
        x, y = self.calib_targets[self.calib_index]
        self.window.eye_wheel.set_calib_target(x, y)

    def capture_current_target(self):
        if not self.is_calibrating:
            return
        if len(self.calib_samples) < self.samples_per_point:
            n = len(self.calib_targets)
            msg = f"NN Gaze: 点 {self.calib_index+1}/{n} 采样 {len(self.calib_samples)}/{self.samples_per_point}，请稍候..."
            self._notify_status(msg, True)
            return

        # 取 median
        arr = np.array(self.calib_samples[-self.samples_per_point:])
        cy, cp = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        self.calib_raw_centers.append((cy, cp))
        self.calib_samples = []
        self.calib_index  += 1

        if self.calib_index >= len(self.calib_targets):
            self._finish_calibration()
        else:
            self._show_target()
            n   = len(self.calib_targets)
            msg = f"NN Gaze: 切换至点 {self.calib_index+1}/{n}，注视后按空格"
            self._notify_status(msg, True)

    def _finish_calibration(self):
        try:
            self._fit_mapping(self.calib_raw_centers, self.calib_targets)
            self._save_calibration()
            self._build_snap_points()
            self.is_calibrating = False
            self.window.eye_wheel.set_calib_target(None, None)
            msg = "NN Gaze 校准完成，已保存"
            self._notify_status(msg, True)
        except Exception as e:
            self.cancel_calibration(f"校准失败: {e}")

    def cancel_calibration(self, message="已取消 NN Gaze 校准"):
        self.is_calibrating = False
        self.calib_samples  = []
        self._last_snapped  = None
        self.window.eye_wheel.set_calib_target(None, None)
        self._notify_status(message, False)

    # ─── ROI 框选（不需要，但保持接口兼容）───────────────────────

    def start_roi_selection(self):
        self.window.on_pcr_status("NN Gaze 模式不需要 ROI 框选", False)

    # ─── 工具 ────────────────────────────────────────────────────

    @staticmethod
    def _to_qimage(bgr: np.ndarray) -> QImage:
        if not bgr.flags["C_CONTIGUOUS"]:
            bgr = np.ascontiguousarray(bgr)
        h, w = bgr.shape[:2]
        return QImage(bgr.data, w, h, w * 3, QImage.Format.Format_BGR888).copy()