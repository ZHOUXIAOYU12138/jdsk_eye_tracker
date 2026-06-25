# -*- coding: utf-8 -*-
"""
EEG 脑电面板 (适配 TGAM 模块)
"""

import numpy as np
from PySide6.QtWidgets import (QFrame, QVBoxLayout, QHBoxLayout, QLabel, 
                                QWidget, QGridLayout)
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QColor, QFont

from .emg_chart import WaveformCanvas


class EEGMeterBar(QWidget):
    """专注度/放松度 仪表条"""
    
    def __init__(self, name, color_hex, parent=None):
        super().__init__(parent)
        self.name = name
        self.value = 0
        self.color = QColor(color_hex)
        self.setFixedHeight(36)
        
    def set_value(self, v):
        self.value = max(0, min(100, v))
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        w, h = self.width(), self.height()
        bar_h = 8
        bar_y = h - bar_h - 4
        
        # 标签和数值
        painter.setPen(QColor(255, 255, 255))
        painter.setFont(QFont("Microsoft YaHei", 10, QFont.Weight.Bold))
        painter.drawText(0, 0, w // 2, h - bar_h - 4, 
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                        self.name)
                        
        painter.setPen(self.color)
        painter.setFont(QFont("Courier New", 12, QFont.Weight.Bold))
        painter.drawText(w // 2, 0, w // 2, h - bar_h - 4,
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                        f"{int(self.value)}")
        
        # 背景条
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 25))
        painter.drawRoundedRect(0, bar_y, w, bar_h, 3, 3)
        
        # 填充条
        painter.setBrush(self.color)
        fill_w = w * (self.value / 100)
        painter.drawRoundedRect(0, bar_y, int(fill_w), bar_h, 3, 3)


class EEGBandBar(QWidget):
    """8频段 功率条 (动态比例)"""
    
    def __init__(self, name, parent=None):
        super().__init__(parent)
        self.name = name
        self.value = 0
        self.max_value = 1000  # 用于动态归一化比例
        self.setFixedHeight(22)
        
    def set_value(self, v, current_max):
        self.value = v
        self.max_value = max(1000, current_max)  # 防止除以0
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        w, h = self.width(), self.height()
        bar_h = 4
        bar_y = h - bar_h - 2
        
        # 标签
        painter.setPen(QColor(255, 255, 255, 200))
        painter.setFont(QFont("Microsoft YaHei", 8))
        painter.drawText(0, 0, w // 2, h - bar_h - 2, 
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                        self.name)
        
        # 数值 (科学计数法或缩写，因为数值可能很大)
        val_str = f"{int(self.value)}"
        if self.value > 10000:
            val_str = f"{self.value/1000:.1f}k"
            
        painter.setPen(QColor(0, 229, 245))
        painter.setFont(QFont("Courier New", 9))
        painter.drawText(w // 2, 0, w // 2, h - bar_h - 2,
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                        val_str)
        
        # 背景条
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 15))
        painter.drawRoundedRect(0, bar_y, w, bar_h, 2, 2)
        
        # 填充条 (基于当前所有频段的最大值进行归一化)
        painter.setBrush(QColor(0, 229, 245, 180))
        ratio = min(1.0, self.value / self.max_value)
        fill_w = w * ratio
        painter.drawRoundedRect(0, bar_y, int(fill_w), bar_h, 2, 2)


class EEGPanel(QFrame):
    """EEG 面板 (TGAM 适配版)"""
    
    BANDS = ['Delta', 'Theta', 'LowAlpha', 'HighAlpha', 
             'LowBeta', 'HighBeta', 'LowGamma', 'MidGamma']
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("eegPanel")
        self.band_values = {band: 0 for band in self.BANDS}
        self._setup_ui()
        self._setup_style()
        
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # 标题
        header = QLabel("● EEG 脑电信号 (TGAM)")
        header.setStyleSheet("""
            color: #ffffff;
            font-size: 13px;
            font-weight: bold;
            padding: 10px 14px 6px;
        """)
        layout.addWidget(header)
        
        # 主体
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(12, 8, 12, 12)
        body_layout.setSpacing(12)
        
        # 1. 顶部：专注度与放松度
        meters_layout = QHBoxLayout()
        meters_layout.setSpacing(16)
        
        self.attention_bar = EEGMeterBar("专注度 Attention", "#ff4444")  # 红色代表专注
        self.meditation_bar = EEGMeterBar("放松度 Meditation", "#00ff00") # 绿色代表放松
        
        meters_layout.addWidget(self.attention_bar)
        meters_layout.addWidget(self.meditation_bar)
        body_layout.addLayout(meters_layout)
        
        # 2. 中部：8个频段功率 (4行2列网格)
        bands_frame = QFrame()
        bands_frame.setStyleSheet("""
            background-color: rgba(0, 12, 22, 0.45);
            border-radius: 8px;
            border: 1px solid rgba(0, 200, 220, 0.06);
        """)
        bands_layout = QGridLayout(bands_frame)
        bands_layout.setContentsMargins(10, 10, 10, 10)
        bands_layout.setSpacing(8)
        
        self.band_bars = {}
        for i, band in enumerate(self.BANDS):
            row = i % 4
            col = i // 4
            bar = EEGBandBar(band)
            self.band_bars[band] = bar
            bands_layout.addWidget(bar, row, col)
            
        body_layout.addWidget(bands_frame)
        
        # 3. 底部：单通道原始波形 (Raw Data)
        raw_layout = QVBoxLayout()
        raw_layout.setSpacing(2)
        
        raw_title = QLabel("原始脑电波形 (Raw Data / Blink)")
        raw_title.setStyleSheet("color: #ffffff; font-size: 11px; font-weight: bold;")
        raw_layout.addWidget(raw_title)
        
        self.raw_canvas = WaveformCanvas(
            y_labels=["2000", "0", "-2000"],
            x_labels=["0", "1s", "2s"]
        )
        # 针对 TGAM 的 Raw Data 范围设置 (-2000 到 2000)
        self.raw_canvas.set_range(-2000, 2000)
        self.raw_canvas.buffer_size = 1024  # 对应你代码里的 RAW_DATA_WINDOW
        self.raw_canvas.pad_left = 34
        self.raw_canvas.wave_color = QColor(180, 100, 255) # 紫色波形区分EMG
        
        raw_layout.addWidget(self.raw_canvas, stretch=1)
        body_layout.addLayout(raw_layout, stretch=1)
        
        layout.addWidget(body, stretch=1)
        
    def _setup_style(self):
        self.setStyleSheet("""
            QFrame#eegPanel {
                background-color: rgba(6, 14, 28, 0.92);
                border: 1px solid rgba(0, 200, 220, 0.22);
                border-radius: 14px;
            }
        """)
        
    # === 数据接口 ===
    
    def set_attention(self, value):
        """设置专注度 (0-100)"""
        self.attention_bar.set_value(value)
        
    def set_meditation(self, value):
        """设置放松度 (0-100)"""
        self.meditation_bar.set_value(value)
        
    def set_power_bands(self, bands_dict):
        """
        批量设置8个频段的功率
        bands_dict: dict, 包含 'Delta', 'Theta' 等键值对
        """
        # 更新内部存储
        for k, v in bands_dict.items():
            if k in self.band_values:
                self.band_values[k] = v
                
        # 找出当前最大值，用于动态调整柱状图比例
        current_max = max(self.band_values.values()) if self.band_values else 1000
        
        # 更新 UI
        for band, bar in self.band_bars.items():
            bar.set_value(self.band_values[band], current_max)
            
    def push_raw_sample(self, sample):
        """推入单个原始脑电样本"""
        self.raw_canvas.push_sample(sample)
        
    def push_raw_samples(self, samples):
        """推入多个原始脑电样本"""
        self.raw_canvas.push_samples(samples)