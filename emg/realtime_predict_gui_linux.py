# -*- coding: utf-8 -*-
"""
Linux端 EMG 实时推理与可视化 (m2cgen 纯净极速版)
完全脱离 sklearn，极致性能！
"""
import sys
import time
import numpy as np
import serial
from collections import deque

from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QLabel, QProgressBar)
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QFont
import pyqtgraph as pg

# ================= 导入纯 Python 模型 =================
# 这里直接导入刚才生成的纯 Python 函数，不需要 joblib 和 sklearn！
try:
    from model_emg import score as rf_score
except ImportError:
    print("错误: 找不到 model_pure.py！请先在 PC 端使用 m2cgen 转换模型并拷贝过来。")
    sys.exit(1)
# ======================================================

# ================= 配置参数 =================
PORT = '/dev/ttyUSB0'  # Linux 默认串口路径
BAUDRATE = 115200
WINDOW_SIZE = 256

MAX_UI_FPS = 30        # 波形最高刷新率 (30帧/秒)
# ============================================

class RealtimePredictThread(QThread):
    data_ready = Signal(np.ndarray, np.ndarray, int, float)
    error_occurred = Signal(str)

    def __init__(self, port, baudrate, parent=None):
        super().__init__(parent)
        self.port = port
        self.baudrate = baudrate
        self.is_running = True
        
        self.last_pred_label = 0
        self.last_motion_prob = 0.0
        self.last_ui_time = 0

    def run(self):
        try:
            ser = serial.Serial(self.port, self.baudrate, timeout=0.1)
        except Exception as e:
            self.error_occurred.emit(f"串口连接失败: {e}\n请尝试运行: sudo chmod 666 {self.port}")
            return

        buffer_bytes = bytearray()
        emg_buffer = deque(maxlen=WINDOW_SIZE)
        ui_interval = 1.0 / MAX_UI_FPS

        while self.is_running:
            if ser.in_waiting > 0:
                try:
                    buffer_bytes.extend(ser.read(ser.in_waiting))
                    
                    if b'\n' in buffer_bytes:
                        lines = buffer_bytes.split(b'\n')
                        buffer_bytes = bytearray(lines.pop())
                        
                        for line in lines:
                            line = line.strip()
                            if not line: continue
                            
                            if line.startswith(b'1='):
                                try:
                                    val = int(line[2:])
                                    emg_buffer.append(val)

                                    if len(emg_buffer) == WINDOW_SIZE:
                                        current_time = time.time()
                                        
                                        # --- 1. 信号处理 ---
                                        data_array = np.array(emg_buffer)
                                        d_min, d_max = np.min(data_array), np.max(data_array)
                                        d_range = d_max - d_min if d_max - d_min > 0 else 1
                                        center = (d_max + d_min) / 2
                                        normalized = (data_array - center) / (d_range / 2)

                                        window = np.hanning(WINDOW_SIZE)
                                        windowed = normalized * window
                                        fft_result = np.abs(np.fft.rfft(windowed))

                                        f_max = np.max(fft_result) if np.max(fft_result) > 0 else 1
                                        fft_normalized = fft_result / f_max

                                        # --- 2. 极速纯 Python 推理 ---
                                        # 直接调用生成的 rf_score 函数，耗时在 0.1 毫秒级别！
                                        features = fft_normalized.tolist()
                                        raw_scores = rf_score(features)
                                        
                                        # m2cgen 随机森林通常返回各类的得分列表，例如 [score_0, score_1]
                                        if isinstance(raw_scores, (list, tuple, np.ndarray)) and len(raw_scores) >= 2:
                                            total = sum(raw_scores)
                                            prob_1 = raw_scores[1] / total if total > 0 else 0.0
                                            self.last_motion_prob = prob_1
                                            self.last_pred_label = 1 if prob_1 >= 0.5 else 0
                                        else:
                                            # 兼容某些单值输出的模型
                                            val_score = float(raw_scores)
                                            self.last_pred_label = 1 if val_score > 0.5 else 0
                                            self.last_motion_prob = val_score

                                        # --- 3. 限制 UI 刷新率防卡顿 ---
                                        if current_time - self.last_ui_time >= ui_interval:
                                            self.data_ready.emit(
                                                normalized, 
                                                fft_normalized, 
                                                self.last_pred_label, 
                                                self.last_motion_prob
                                            )
                                            self.last_ui_time = current_time

                                        # --- 4. 滑动窗口 ---
                                        for _ in range(WINDOW_SIZE // 2):
                                            emg_buffer.popleft()

                                except Exception:
                                    pass
                except Exception as e:
                    print(f"读取异常: {e}")
        ser.close()

    def stop(self):
        self.is_running = False
        self.wait()


class PredictWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EMG 实时动作识别 (m2cgen 极速版)")
        self.resize(800, 650)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        status_layout = QVBoxLayout()
        self.lbl_result = QLabel("等待数据...")
        self.lbl_result.setFont(QFont("Sans Serif", 36, QFont.Bold))
        self.lbl_result.setAlignment(Qt.AlignCenter)
        self.lbl_result.setStyleSheet("color: gray; padding: 10px;")
        status_layout.addWidget(self.lbl_result)

        prob_layout = QHBoxLayout()
        lbl_prob = QLabel("动作置信度:")
        lbl_prob.setFont(QFont("Sans Serif", 12))
        self.bar_prob = QProgressBar()
        self.bar_prob.setRange(0, 100)
        self.bar_prob.setValue(0)
        self.bar_prob.setTextVisible(True)
        self.bar_prob.setFixedHeight(25)
        prob_layout.addWidget(lbl_prob)
        prob_layout.addWidget(self.bar_prob)
        status_layout.addLayout(prob_layout)

        layout.addLayout(status_layout)

        self.plot_time = pg.PlotWidget(title="实时时域波形")
        self.plot_time.setYRange(-1.2, 1.2)
        self.plot_time.setMouseEnabled(x=False, y=False)
        self.plot_time.hideButtons()
        self.curve_time = self.plot_time.plot(pen=pg.mkPen('y', width=1.5))
        layout.addWidget(self.plot_time)

        self.plot_fft = pg.PlotWidget(title="实时频域特征")
        self.plot_fft.setYRange(0, 1.1)
        self.plot_fft.setMouseEnabled(x=False, y=False)
        self.plot_fft.hideButtons()
        self.curve_fft = self.plot_fft.plot(pen=pg.mkPen('c', width=1.5), fillLevel=0, brush=(0, 255, 255, 80))
        layout.addWidget(self.plot_fft)

        self.worker = RealtimePredictThread(PORT, BAUDRATE)
        self.worker.data_ready.connect(self.update_ui)
        self.worker.error_occurred.connect(self.show_error)
        self.worker.start()

    def update_ui(self, time_data, fft_data, pred_label, motion_prob):
        self.curve_time.setData(time_data)
        self.curve_fft.setData(fft_data)

        if pred_label == 1:
            self.lbl_result.setText("识别结果: 晃动手指")
            self.lbl_result.setStyleSheet("color: #FF3333; background-color: #FFE6E6; border-radius: 10px;")
        else:
            self.lbl_result.setText("识别结果: 静止")
            self.lbl_result.setStyleSheet("color: #33CC33; background-color: #E6FFE6; border-radius: 10px;")

        prob_percent = int(motion_prob * 100)
        self.bar_prob.setValue(prob_percent)

        if prob_percent > 50:
            self.bar_prob.setStyleSheet("QProgressBar::chunk { background-color: #FF3333; }")
        else:
            self.bar_prob.setStyleSheet("QProgressBar::chunk { background-color: #33CC33; }")

    def show_error(self, err_msg):
        self.lbl_result.setText("发生错误")
        self.lbl_result.setStyleSheet("color: red; font-size: 16px;")
        print(err_msg)

    def closeEvent(self, event):
        self.worker.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PredictWindow()
    window.show()
    sys.exit(app.exec())