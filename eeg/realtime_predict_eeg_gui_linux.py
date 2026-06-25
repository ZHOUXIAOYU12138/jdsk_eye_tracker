# -*- coding: utf-8 -*-
"""
Linux端 TGAM 脑电(皱眉) 实时推理与可视化 (m2cgen 纯净极速版)
完全脱离 sklearn，极致性能，防卡顿！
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
# 直接导入生成的纯 Python 函数，无需 sklearn 和 joblib！
try:
    from model_eeg import score as rf_score
except ImportError:
    print("错误: 找不到 model_pure.py！请先在 PC 端使用 m2cgen 转换 eeg_rf_model.pkl 并拷贝过来。")
    sys.exit(1)
# ======================================================

# ================= 配置参数 =================
PORT = '/dev/ttyACM0'
BAUDRATE = 115200
WINDOW_SIZE = 512

MAX_UI_FPS = 30        # 波形最高刷新率 (30帧/秒)
# ============================================

class TGAMPredictThread(QThread):
    data_ready = Signal(np.ndarray, np.ndarray, int, float)
    error_occurred = Signal(str)

    def __init__(self, port, baudrate, parent=None):
        super().__init__(parent)
        self.port = port
        self.baudrate = baudrate
        self.is_running = True
        
        # 状态缓存与时间戳
        self.last_pred_label = 0
        self.last_motion_prob = 0.0
        self.last_ui_time = 0

    def run(self):
        try:
            ser = serial.Serial(self.port, self.baudrate, timeout=1)
        except Exception as e:
            self.error_occurred.emit(f"串口连接失败: {e}\n请尝试: sudo chmod 666 {self.port}")
            return

        raw_buffer = deque(maxlen=WINDOW_SIZE)
        state = 'SYNC1'
        payload_length = 0
        payload = []
        payload_sum = 0
        
        ui_interval = 1.0 / MAX_UI_FPS

        while self.is_running:
            if ser.in_waiting > 0:
                try:
                    # 核心优化：块读取
                    chunk = ser.read(ser.in_waiting)
                    for b in chunk:
                        if state == 'SYNC1':
                            if b == 0xAA: state = 'SYNC2'
                        elif state == 'SYNC2':
                            if b == 0xAA:
                                state = 'PLENGTH'
                            else:
                                state = 'SYNC1'
                        elif state == 'PLENGTH':
                            if b > 169:
                                state = 'SYNC1'
                            else:
                                payload_length = b
                                payload = []
                                payload_sum = 0
                                state = 'PAYLOAD'
                        elif state == 'PAYLOAD':
                            payload.append(b)
                            payload_sum += b
                            if len(payload) == payload_length:
                                state = 'CHECKSUM'
                        elif state == 'CHECKSUM':
                            if b == ((~payload_sum) & 0xFF):
                                i = 0
                                while i < len(payload):
                                    code = payload[i]
                                    i += 1
                                    if code == 0x80:
                                        vlen = payload[i]
                                        i += 1
                                        if vlen == 2:
                                            raw = (payload[i] << 8) | payload[i + 1]
                                            if raw >= 32768: raw -= 65536
                                            raw_buffer.append(raw)

                                            if len(raw_buffer) == WINDOW_SIZE:
                                                current_time = time.time()
                                                
                                                # --- 1. 信号处理 ---
                                                data_array = np.array(raw_buffer)
                                                d_min, d_max = np.min(data_array), np.max(data_array)
                                                d_range = (d_max - d_min) if (d_max - d_min) > 0 else 1
                                                center = (d_max + d_min) / 2
                                                normalized = (data_array - center) / (d_range / 2)

                                                window = np.hanning(WINDOW_SIZE)
                                                fft_result = np.abs(np.fft.rfft(normalized * window))
                                                f_max = np.max(fft_result) if np.max(fft_result) > 0 else 1
                                                fft_normalized = fft_result / f_max

                                                # --- 2. 极速纯 Python 推理 ---
                                                features = fft_normalized.tolist()
                                                raw_scores = rf_score(features)
                                                
                                                # 解析 m2cgen 的输出得分
                                                if isinstance(raw_scores, (list, tuple, np.ndarray)) and len(raw_scores) >= 2:
                                                    total = sum(raw_scores)
                                                    prob_1 = raw_scores[1] / total if total > 0 else 0.0
                                                    self.last_motion_prob = prob_1
                                                    self.last_pred_label = 1 if prob_1 >= 0.5 else 0
                                                else:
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
                                                    raw_buffer.popleft()
                                        i += vlen
                                    else:
                                        if code > 0x7F:
                                            if i < len(payload):
                                                i += (1 + payload[i])
                            state = 'SYNC1'
                except Exception as e:
                    print(f"读取异常: {e}")
        ser.close()

    def stop(self):
        self.is_running = False
        self.wait()


class PredictWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TGAM 皱眉实时识别 (m2cgen 极速版)")
        self.resize(800, 650)
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        status_layout = QVBoxLayout()
        self.lbl_result = QLabel("等待数据...")
        self.lbl_result.setFont(QFont("Sans Serif", 36, QFont.Bold))
        self.lbl_result.setAlignment(Qt.AlignCenter)
        status_layout.addWidget(self.lbl_result)

        prob_layout = QHBoxLayout()
        self.bar_prob = QProgressBar()
        self.bar_prob.setRange(0, 100)
        self.bar_prob.setFixedHeight(25)
        prob_layout.addWidget(QLabel("皱眉概率:"))
        prob_layout.addWidget(self.bar_prob)
        status_layout.addLayout(prob_layout)
        layout.addLayout(status_layout)

        # 禁用鼠标交互，隐藏按钮，大幅降低 CPU 占用
        self.plot_time = pg.PlotWidget(title="实时 Raw Data")
        self.plot_time.setYRange(-1.2, 1.2)
        self.plot_time.setMouseEnabled(x=False, y=False)
        self.plot_time.hideButtons()
        self.curve_time = self.plot_time.plot(pen='y')
        layout.addWidget(self.plot_time)

        self.plot_fft = pg.PlotWidget(title="实时 FFT 特征")
        self.plot_fft.setYRange(0, 1.1)
        self.plot_fft.setMouseEnabled(x=False, y=False)
        self.plot_fft.hideButtons()
        self.curve_fft = self.plot_fft.plot(pen='c', fillLevel=0, brush=(0, 255, 255, 80))
        layout.addWidget(self.plot_fft)

        self.worker = TGAMPredictThread(PORT, BAUDRATE)
        self.worker.data_ready.connect(self.update_ui)
        self.worker.error_occurred.connect(lambda e: self.lbl_result.setText(f"错误: {e}"))
        self.worker.start()

    def update_ui(self, time_data, fft_data, pred_label, motion_prob):
        self.curve_time.setData(time_data)
        self.curve_fft.setData(fft_data)

        if pred_label == 1:
            self.lbl_result.setText("识别结果: 皱眉")
            self.lbl_result.setStyleSheet("color: #FF3333; background-color: #FFE6E6; border-radius: 10px;")
        else:
            self.lbl_result.setText("识别结果: 不皱眉")
            self.lbl_result.setStyleSheet("color: #33CC33; background-color: #E6FFE6; border-radius: 10px;")

        prob_percent = int(motion_prob * 100)
        self.bar_prob.setValue(prob_percent)
        self.bar_prob.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {'#FF3333' if prob_percent > 50 else '#33CC33'}; }}")

    def closeEvent(self, event):
        self.worker.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PredictWindow()
    window.show()
    sys.exit(app.exec())