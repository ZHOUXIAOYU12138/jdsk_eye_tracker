# -*- coding: utf-8 -*-
"""
Linux端 TGAM 脑电(皱眉) FFT 特征采集脚本 (带阈值过滤)
"""
import sys
import csv
import numpy as np
import serial
from collections import deque

from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QPushButton, QLabel, QSlider, QProgressBar)
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QFont
import pyqtgraph as pg

# ================= 配置参数 =================
PORT = '/dev/ttyACM0'  # Linux 默认串口路径，若不同请修改
BAUDRATE = 115200
WINDOW_SIZE = 512
CSV_FILENAME = "eeg_frown_dataset.csv"
# ============================================

class TGAMCollectorThread(QThread):
    data_ready = Signal(np.ndarray, np.ndarray, float, bool)
    count_updated = Signal(int)
    error_occurred = Signal(str)

    def __init__(self, port, baudrate, csv_filename, parent=None):
        super().__init__(parent)
        self.port = port
        self.baudrate = baudrate
        self.csv_filename = csv_filename
        self.is_running = True
        self.current_label = 0
        self.sample_count = 0
        self.threshold = 200

    def set_label(self, label):
        self.current_label = label

    def set_threshold(self, val):
        self.threshold = val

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

        with open(self.csv_filename, mode='w', newline='') as f:
            writer = csv.writer(f)
            header = ['label'] + [f'fft_{i}' for i in range(WINDOW_SIZE // 2 + 1)]
            writer.writerow(header)

            while self.is_running:
                if ser.in_waiting > 0:
                    try:
                        # 核心优化：块读取，极大地减少系统调用开销
                        chunk = ser.read(ser.in_waiting)
                        for b in chunk:
                            # TGAM 协议状态机解析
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
                                calculated_checksum = (~payload_sum) & 0xFF
                                if b == calculated_checksum:
                                    # 解析 Payload
                                    i = 0
                                    while i < len(payload):
                                        code = payload[i]
                                        i += 1
                                        if code == 0x80:  # Raw Data
                                            vlen = payload[i]
                                            i += 1
                                            if vlen == 2:
                                                high = payload[i]
                                                low = payload[i + 1]
                                                raw = (high << 8) | low
                                                if raw >= 32768: raw -= 65536
                                                raw_buffer.append(raw)

                                                # 缓冲区满，提取特征
                                                if len(raw_buffer) == WINDOW_SIZE:
                                                    data_array = np.array(raw_buffer)
                                                    d_min, d_max = np.min(data_array), np.max(data_array)
                                                    amplitude = d_max - d_min

                                                    d_range = amplitude if amplitude > 0 else 1
                                                    center = (d_max + d_min) / 2
                                                    normalized = (data_array - center) / (d_range / 2)

                                                    window = np.hanning(WINDOW_SIZE)
                                                    windowed = normalized * window
                                                    fft_result = np.abs(np.fft.rfft(windowed))
                                                    f_max = np.max(fft_result) if np.max(fft_result) > 0 else 1
                                                    fft_normalized = fft_result / f_max

                                                    is_saved = False
                                                    if self.current_label == 1 and amplitude >= self.threshold:
                                                        writer.writerow([self.current_label] + fft_normalized.tolist())
                                                        self.sample_count += 1
                                                        is_saved = True
                                                    elif self.current_label == 0 and amplitude < self.threshold:
                                                        writer.writerow([self.current_label] + fft_normalized.tolist())
                                                        self.sample_count += 1
                                                        is_saved = True

                                                    self.data_ready.emit(normalized, fft_normalized, amplitude, is_saved)
                                                    if is_saved:
                                                        self.count_updated.emit(self.sample_count)

                                                    # 滑动窗口 (步长 128)
                                                    for _ in range(WINDOW_SIZE // 2):
                                                        raw_buffer.popleft()
                                            i += vlen
                                        else:
                                            if code > 0x7F:
                                                if i < len(payload):
                                                    vlen = payload[i]
                                                    i += (1 + vlen)
                                state = 'SYNC1'
                    except Exception as e:
                        print(f"读取异常: {e}")
        ser.close()

    def stop(self):
        self.is_running = False
        self.wait()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TGAM 皱眉数据采集 (Linux版)")
        self.resize(850, 700)
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        status_layout = QHBoxLayout()
        self.lbl_status = QLabel("当前模式: 【不皱眉】 (Label=0)")
        self.lbl_status.setFont(QFont("Sans Serif", 16, QFont.Bold))
        self.lbl_status.setStyleSheet("color: green;")
        self.lbl_count = QLabel("已保存: 0")
        self.lbl_count.setFont(QFont("Sans Serif", 14, QFont.Bold))
        status_layout.addWidget(self.lbl_status)
        status_layout.addStretch()
        status_layout.addWidget(self.lbl_count)
        layout.addLayout(status_layout)

        thresh_layout = QVBoxLayout()
        amp_layout = QHBoxLayout()
        self.lbl_amp = QLabel("当前波幅: 0")
        self.bar_amp = QProgressBar()
        self.bar_amp.setRange(0, 2000)
        amp_layout.addWidget(self.lbl_amp)
        amp_layout.addWidget(self.bar_amp)
        thresh_layout.addLayout(amp_layout)

        slider_layout = QHBoxLayout()
        self.lbl_thresh = QLabel("过滤阈值: 200")
        self.slider_thresh = QSlider(Qt.Horizontal)
        self.slider_thresh.setRange(50, 1500)
        self.slider_thresh.setValue(200)
        self.slider_thresh.valueChanged.connect(self.on_threshold_changed)
        slider_layout.addWidget(self.lbl_thresh)
        slider_layout.addWidget(self.slider_thresh)
        thresh_layout.addLayout(slider_layout)
        layout.addLayout(thresh_layout)

        btn_layout = QHBoxLayout()
        self.btn_rest = QPushButton("录制不皱眉 (按 '0')")
        self.btn_move = QPushButton("录制皱眉 (按 '1')")
        self.btn_rest.clicked.connect(lambda: self.set_label(0))
        self.btn_move.clicked.connect(lambda: self.set_label(1))
        btn_layout.addWidget(self.btn_rest)
        btn_layout.addWidget(self.btn_move)
        layout.addLayout(btn_layout)

        self.plot_time = pg.PlotWidget(title="Raw Data (归一化)")
        self.plot_time.setYRange(-1.2, 1.2)
        self.curve_time = self.plot_time.plot(pen='y')
        layout.addWidget(self.plot_time)

        self.plot_fft = pg.PlotWidget(title="FFT 频域特征")
        self.plot_fft.setYRange(0, 1.1)
        self.curve_fft = self.plot_fft.plot(pen='c', fillLevel=0, brush=(0, 255, 255, 80))
        layout.addWidget(self.plot_fft)

        self.worker = TGAMCollectorThread(PORT, BAUDRATE, CSV_FILENAME)
        self.worker.data_ready.connect(self.update_ui)
        self.worker.count_updated.connect(lambda c: self.lbl_count.setText(f"已保存: {c}"))
        self.worker.error_occurred.connect(lambda e: self.lbl_status.setText(e))
        self.worker.start()

    def on_threshold_changed(self, val):
        self.lbl_thresh.setText(f"过滤阈值: {val}")
        self.worker.set_threshold(val)

    def set_label(self, label):
        self.worker.set_label(label)
        if label == 0:
            self.lbl_status.setText("当前模式: 【不皱眉】 (Label=0)")
            self.lbl_status.setStyleSheet("color: green;")
        else:
            self.lbl_status.setText("当前模式: 【皱眉】 (Label=1)")
            self.lbl_status.setStyleSheet("color: red;")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_0:
            self.set_label(0)
        elif event.key() == Qt.Key_1:
            self.set_label(1)

    def update_ui(self, time_data, fft_data, amplitude, is_saved):
        self.curve_time.setData(time_data)
        self.curve_fft.setData(fft_data)
        self.lbl_amp.setText(f"当前波幅: {int(amplitude)}")
        self.bar_amp.setValue(int(amplitude))
        if is_saved:
            self.bar_amp.setStyleSheet("QProgressBar::chunk { background-color: #33CC33; }")
        else:
            self.bar_amp.setStyleSheet("QProgressBar::chunk { background-color: #CCCCCC; }")

    def closeEvent(self, event):
        self.worker.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())