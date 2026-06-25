# -*- coding: utf-8 -*-
"""
Linux端 EMG FFT 特征采集脚本 (带阈值过滤与可视化)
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
PORT = '/dev/ttyUSB0'  # Linux 默认串口路径
BAUDRATE = 115200
WINDOW_SIZE = 256
CSV_FILENAME = "emg_fft_dataset.csv"
# ============================================

class DataCollectorThread(QThread):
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
        self.threshold = 50

    def set_label(self, label):
        self.current_label = label

    def set_threshold(self, val):
        self.threshold = val

    def run(self):
        try:
            ser = serial.Serial(self.port, self.baudrate, timeout=0.1)
        except Exception as e:
            self.error_occurred.emit(f"串口连接失败: {e}\n请尝试运行: sudo chmod 666 {self.port}")
            return

        buffer_bytes = bytearray()
        emg_buffer = deque(maxlen=WINDOW_SIZE)

        with open(self.csv_filename, mode='w', newline='') as f:
            writer = csv.writer(f)
            header = ['label'] + [f'fft_{i}' for i in range(WINDOW_SIZE // 2 + 1)]
            writer.writerow(header)

            while self.is_running:
                if ser.in_waiting > 0:
                    try:
                        buffer_bytes.extend(ser.read(ser.in_waiting))
                        
                        # 极速字节流解析
                        if b'\n' in buffer_bytes:
                            lines = buffer_bytes.split(b'\n')
                            buffer_bytes = bytearray(lines.pop())
                            
                            for line in lines:
                                line = line.strip()
                                if not line: continue
                                
                                try:
                                    s = line.decode('ascii')
                                    if s.startswith('1='):
                                        val = int(s[2:])
                                        emg_buffer.append(val)

                                        if len(emg_buffer) == WINDOW_SIZE:
                                            data_array = np.array(emg_buffer)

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


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EMG 智能过滤采集工具 (Linux版)")
        self.resize(850, 700)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        status_layout = QHBoxLayout()
        self.lbl_status = QLabel("当前模式: 【静止】 (Label=0)")
        self.lbl_status.setFont(QFont("Arial", 16, QFont.Bold))
        self.lbl_status.setStyleSheet("color: green;")

        self.lbl_count = QLabel("已保存样本: 0")
        self.lbl_count.setFont(QFont("Arial", 14, QFont.Bold))
        self.lbl_count.setStyleSheet("color: blue;")

        status_layout.addWidget(self.lbl_status)
        status_layout.addStretch()
        status_layout.addWidget(self.lbl_count)
        layout.addLayout(status_layout)

        thresh_layout = QVBoxLayout()
        amp_layout = QHBoxLayout()
        self.lbl_amp = QLabel("当前信号幅度: 0")
        self.lbl_amp.setFixedWidth(150)
        self.bar_amp = QProgressBar()
        self.bar_amp.setRange(0, 5000)
        self.bar_amp.setValue(0)
        amp_layout.addWidget(self.lbl_amp)
        amp_layout.addWidget(self.bar_amp)
        thresh_layout.addLayout(amp_layout)

        slider_layout = QHBoxLayout()
        self.lbl_thresh = QLabel("过滤阈值: 50")
        self.lbl_thresh.setFixedWidth(150)
        self.slider_thresh = QSlider(Qt.Horizontal)
        self.slider_thresh.setRange(10, 3000)
        self.slider_thresh.setValue(50)
        self.slider_thresh.valueChanged.connect(self.on_threshold_changed)
        slider_layout.addWidget(self.lbl_thresh)
        slider_layout.addWidget(self.slider_thresh)
        thresh_layout.addLayout(slider_layout)

        layout.addLayout(thresh_layout)

        btn_layout = QHBoxLayout()
        self.btn_rest = QPushButton("录制静止 (按 '0')")
        self.btn_move = QPushButton("录制晃动 (按 '1')")
        self.btn_rest.clicked.connect(lambda: self.set_label(0))
        self.btn_move.clicked.connect(lambda: self.set_label(1))
        btn_layout.addWidget(self.btn_rest)
        btn_layout.addWidget(self.btn_move)
        layout.addLayout(btn_layout)

        self.plot_time = pg.PlotWidget(title="时域波形 (归一化)")
        self.plot_time.setYRange(-1.2, 1.2)
        self.curve_time = self.plot_time.plot(pen='y')
        layout.addWidget(self.plot_time)

        self.plot_fft = pg.PlotWidget(title="频域波形 (FFT)")
        self.plot_fft.setYRange(0, 1.1)
        self.curve_fft = self.plot_fft.plot(pen='c', fillLevel=0, brush=(0, 255, 255, 80))
        layout.addWidget(self.plot_fft)

        self.worker = DataCollectorThread(PORT, BAUDRATE, CSV_FILENAME)
        self.worker.data_ready.connect(self.update_ui)
        self.worker.count_updated.connect(self.update_count)
        self.worker.error_occurred.connect(lambda e: self.lbl_status.setText(e))
        self.worker.start()

    def on_threshold_changed(self, val):
        self.lbl_thresh.setText(f"过滤阈值: {val}")
        self.worker.set_threshold(val)

    def set_label(self, label):
        self.worker.set_label(label)
        if label == 0:
            self.lbl_status.setText("当前模式: 【静止】 (Label=0)")
            self.lbl_status.setStyleSheet("color: green;")
        else:
            self.lbl_status.setText("当前模式: 【晃动】 (Label=1)")
            self.lbl_status.setStyleSheet("color: red;")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_0:
            self.set_label(0)
        elif event.key() == Qt.Key_1:
            self.set_label(1)

    def update_ui(self, time_data, fft_data, amplitude, is_saved):
        self.curve_time.setData(time_data)
        self.curve_fft.setData(fft_data)
        self.lbl_amp.setText(f"当前信号幅度: {int(amplitude)}")
        self.bar_amp.setValue(int(amplitude))

        if is_saved:
            self.bar_amp.setStyleSheet("QProgressBar::chunk { background-color: #33CC33; }")
        else:
            self.bar_amp.setStyleSheet("QProgressBar::chunk { background-color: #CCCCCC; }")

    def update_count(self, count):
        self.lbl_count.setText(f"已保存样本: {count}")

    def closeEvent(self, event):
        self.worker.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())