# -*- coding: utf-8 -*-
"""
EMG 波形图组件
"""

import numpy as np
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QGridLayout
from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import QPainter, QPen, QColor, QBrush, QLinearGradient, QPainterPath, QFont, QPolygonF
from PySide6.QtOpenGLWidgets import QOpenGLWidget

class WaveformCanvas(QOpenGLWidget):
    """波形绘制画布"""
    
    def __init__(self, y_labels=None, x_labels=None, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(80)
        
        self.y_labels = y_labels or []
        self.x_labels = x_labels or []
        
        # 数据缓冲
        self.buffer_size = 256
        self.data = np.zeros(self.buffer_size)
        self.write_pos = 0
        self.count = 0
        
        # 显示范围
        self.y_min = -1.2
        self.y_max = 1.2
        
        # 阈值线
        self.threshold = None
        self.threshold_color = QColor(255, 200, 0, 64)
        
        # 波形颜色
        self.wave_color = QColor(0, 212, 212)
        self.wave_color_active = QColor(255, 200, 0)
        self.is_active = False
        
        # 填充
        self.fill_enabled = False
        self.fill_color = QColor(0, 212, 212, 38)
        
        # 边距
        self.pad_left = 34
        self.pad_bottom = 16
        self.pad_right = 4
        self.pad_top = 4

    def _check_buffer(self):
        """检查并同步缓冲区大小。如果外部修改了 buffer_size，则重建数组"""
        if len(self.data) != self.buffer_size:
            self.data = np.zeros(self.buffer_size)
            self.write_pos = 0
            self.count = 0
        
    def push_sample(self, sample):
        """推入单个样本"""
        self._check_buffer()
        self.data[self.write_pos] = sample
        self.write_pos = (self.write_pos + 1) % self.buffer_size
        if self.count < self.buffer_size:
            self.count += 1

    def push_samples(self, samples):
        """推入多个样本"""
        self._check_buffer()
        for sample in samples:
            self.data[self.write_pos] = sample
            self.write_pos = (self.write_pos + 1) % self.buffer_size
            if self.count < self.buffer_size:
                self.count += 1
            
    def get_data(self, n=None):
        """获取最近 n 个样本"""
        if n is None:
            n = self.count
        n = min(n, self.count)
        if n == 0:
            return np.array([])
        start = (self.write_pos - n + self.buffer_size) % self.buffer_size
        if start + n <= self.buffer_size:
            return self.data[start:start+n].copy()
        else:
            return np.concatenate([self.data[start:], self.data[:self.write_pos]])
            
    def set_range(self, y_min, y_max):
        self.y_min = y_min
        self.y_max = y_max
        
    def set_threshold(self, value):
        self.threshold = value
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        
        w, h = self.width(), self.height()
        plot_x = self.pad_left
        plot_y = self.pad_top
        plot_w = w - self.pad_left - self.pad_right
        plot_h = h - self.pad_top - self.pad_bottom
        
        # 背景
        painter.fillRect(0, 0, w, h, QColor(0, 12, 22, 128))
        
        # 网格
        painter.setPen(QPen(QColor(255, 255, 255, 15), 0.5))
        for i in range(5):
            y = plot_y + (plot_h / 4) * i
            painter.drawLine(int(plot_x), int(y), int(w - self.pad_right), int(y))
        for i in range(6):
            x = plot_x + (plot_w / 5) * i
            painter.drawLine(int(x), int(plot_y), int(x), int(plot_y + plot_h))
            
        # 零线
        if self.y_min < 0 < self.y_max:
            zero_y = plot_y + plot_h * (self.y_max / (self.y_max - self.y_min))
            painter.setPen(QPen(QColor(255, 255, 255, 30), 1))
            painter.drawLine(int(plot_x), int(zero_y), int(w - self.pad_right), int(zero_y))
            
        # 阈值线
        if self.threshold is not None:
            th_y = plot_y + plot_h * (1 - (self.threshold - self.y_min) / (self.y_max - self.y_min))
            painter.setPen(QPen(self.threshold_color, 1, Qt.PenStyle.DashLine))
            painter.drawLine(int(plot_x), int(th_y), int(w - self.pad_right), int(th_y))
            
        # 波形 (高性能绘制)
        data = self.get_data()
        if len(data) >= 2:
            color = self.wave_color_active if self.is_active else self.wave_color
            painter.setPen(QPen(color, 1))
            
            # 使用 QPolygonF 批量渲染，极大提升性能
            polygon = QPolygonF()
            data_len = len(data)
            y_range = self.y_max - self.y_min
            
            for idx in range(data_len):
                x = plot_x + (idx / (data_len - 1)) * plot_w
                normalized = (data[idx] - self.y_min) / y_range
                y = plot_y + plot_h * (1 - normalized)
                y = max(plot_y, min(plot_y + plot_h, y))
                polygon.append(QPointF(x, y))
                
            painter.drawPolyline(polygon)
            
            # 填充
            if self.fill_enabled:
                path = QPainterPath()
                path.addPolygon(polygon)
                path.lineTo(polygon.last().x(), plot_y + plot_h)
                path.lineTo(plot_x, plot_y + plot_h)
                path.closeSubpath()
                painter.fillPath(path, QBrush(self.fill_color))
                
        # Y 轴标签
        painter.setPen(QPen(QColor(255, 255, 255), 1))
        painter.setFont(QFont("Courier New", 9, QFont.Weight.Bold))
        for i, label in enumerate(self.y_labels):
            y = plot_y + (plot_h / (len(self.y_labels) - 1)) * i if len(self.y_labels) > 1 else plot_y + plot_h / 2
            painter.drawText(QRectF(0, y - 8, self.pad_left - 4, 16), 
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)
                           
        # X 轴标签
        for i, label in enumerate(self.x_labels):
            x = plot_x + (plot_w / (len(self.x_labels) - 1)) * i if len(self.x_labels) > 1 else plot_x + plot_w / 2
            painter.drawText(QRectF(x - 20, h - self.pad_bottom, 40, self.pad_bottom),
                           Qt.AlignmentFlag.AlignCenter, label)


class EMGSlider(QWidget):
    """EMG 强度滑块"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(14)
        self.value = 0.0
        
    def set_value(self, v):
        self.value = max(0, min(1, v))
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        w, h = self.width(), self.height()
        dot_r = 5
        painter.setBrush(QBrush(QColor(0, 212, 212)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(0, (h - dot_r * 2) // 2, dot_r * 2, dot_r * 2)
        
        track_x = dot_r * 2 + 8
        track_w = w - track_x
        track_h = 3
        track_y = (h - track_h) // 2
        
        painter.setBrush(QBrush(QColor(17, 30, 54)))
        painter.drawRoundedRect(int(track_x), int(track_y), int(track_w), int(track_h), 2, 2)
        
        fill_w = track_w * self.value
        gradient = QLinearGradient(track_x, 0, track_x + fill_w, 0)
        gradient.setColorAt(0, QColor(0, 212, 212))
        gradient.setColorAt(1, QColor(0, 138, 138))
        painter.setBrush(QBrush(gradient))
        painter.drawRoundedRect(int(track_x), int(track_y), int(fill_w), int(track_h), 2, 2)


class EMGPanel(QFrame):
    """EMG 面板"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("emgPanel")
        self.setStyleSheet("""
            QFrame#emgPanel {
                background-color: rgba(6, 14, 28, 0.92);
                border: 1px solid rgba(0, 200, 220, 0.22);
                border-radius: 14px;
            }
        """)
        self._setup_ui()
        
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        header = QLabel("● EMG 肌电信号")
        header.setStyleSheet("color: #ffffff; font-size: 13px; font-weight: bold; padding: 10px 14px 6px;")
        layout.addWidget(header)
        
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(10, 0, 10, 8)
        body_layout.setSpacing(8)
        
        label_row = QHBoxLayout()
        label_row.addWidget(QLabel("时域波形 (归一化)"))
        label_row.addStretch()
        label_row.addWidget(QLabel("Activation"))
        for lbl in body.findChildren(QLabel):
            lbl.setStyleSheet("color: #ffffff; font-size: 11px;")
        body_layout.addLayout(label_row)
        
        self.main_canvas = WaveformCanvas(
            y_labels=["1.2", "0.6", "0", "-0.6", "-1.2"],
            x_labels=["0", "64", "128", "192", "256"]
        )
        self.main_canvas.set_range(-1.2, 1.2)
        self.main_canvas.setMinimumHeight(80) 
        self.main_canvas.setMaximumHeight(120)
        body_layout.addWidget(self.main_canvas, stretch=2)
        
        self.slider = EMGSlider()
        body_layout.addWidget(self.slider)
        
        bottom = QWidget()
        bottom_layout = QGridLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(6)
        
        rms_frame = QFrame()
        rms_frame.setStyleSheet("background-color: rgba(0, 12, 22, 0.45); border-radius: 8px; border: 1px solid rgba(0, 200, 220, 0.06);")
        rms_layout = QVBoxLayout(rms_frame)
        rms_layout.setContentsMargins(4, 4, 4, 4)
        rms_layout.setSpacing(2)
        rms_title = QLabel("Envelope (RMS)")
        rms_title.setStyleSheet("color: #ffffff; font-size: 10px; font-weight: bold;")
        rms_layout.addWidget(rms_title)
        self.rms_canvas = WaveformCanvas(
            y_labels=["2k", "1k", "0"],
            x_labels=["0", "20", "40"]
        )
        self.rms_canvas.set_range(0, 2048)
        self.rms_canvas.set_threshold(800)
        self.rms_canvas.pad_left = 26
        rms_layout.addWidget(self.rms_canvas, stretch=1)
        bottom_layout.addWidget(rms_frame, 0, 0)
        
        fft_frame = QFrame()
        fft_frame.setStyleSheet("background-color: rgba(0, 12, 22, 0.45); border-radius: 8px; border: 1px solid rgba(0, 200, 220, 0.06);")
        fft_layout = QVBoxLayout(fft_frame)
        fft_layout.setContentsMargins(4, 4, 4, 4)
        fft_layout.setSpacing(2)
        fft_title = QLabel("频域波形 (FFT)")
        fft_title.setStyleSheet("color: #ffffff; font-size: 10px; font-weight: bold;")
        fft_layout.addWidget(fft_title)
        self.fft_canvas = WaveformCanvas(
            y_labels=["1.1", "0.5", "0"],
            x_labels=["0", "64", "128"]
        )
        self.fft_canvas.set_range(0, 1.1)
        self.fft_canvas.fill_enabled = True
        self.fft_canvas.pad_left = 26
        fft_layout.addWidget(self.fft_canvas, stretch=1)
        bottom_layout.addWidget(fft_frame, 0, 1)
        
        body_layout.addWidget(bottom, stretch=3)
        bottom.setMinimumHeight(140)
        
        layout.addWidget(body, stretch=1)
        
    def push_raw_samples(self, samples):
        self.main_canvas.buffer_size = len(samples)
        self.main_canvas.data = np.array(samples)
        self.main_canvas.count = len(samples)
        self.main_canvas.write_pos = 0
        
    def push_rms(self, value):
        self.rms_canvas.push_sample(value)
        self.slider.set_value(value / 2048)
        
    def set_fft_data(self, fft_magnitudes, max_val=None):
        self.fft_canvas.buffer_size = len(fft_magnitudes)
        self.fft_canvas.data = np.array(fft_magnitudes)
        self.fft_canvas.count = len(fft_magnitudes)
        self.fft_canvas.write_pos = 0
        
    def set_active(self, active):
        self.main_canvas.is_active = active