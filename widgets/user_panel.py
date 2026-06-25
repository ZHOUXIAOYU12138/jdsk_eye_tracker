# -*- coding: utf-8 -*-
"""
用户信息面板
"""

from PySide6.QtWidgets import (QFrame, QVBoxLayout, QHBoxLayout, QLabel, 
                                QWidget, QGridLayout)
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QPainter, QBrush, QColor, QPen


class AvatarWidget(QWidget):
    """头像组件"""
    
    def __init__(self, size=60, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.pixmap = None
        
    def set_image(self, pixmap):
        self.pixmap = pixmap
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        size = min(self.width(), self.height())
        
        # 外圈
        painter.setPen(QPen(QColor(0, 229, 245), 2))
        painter.setBrush(QBrush(QColor(0, 229, 245, 25)))
        painter.drawEllipse(1, 1, size - 2, size - 2)
        
        # 头像
        if self.pixmap:
            # 创建圆形裁剪
            path = QPainter()
            mask = QPixmap(size - 8, size - 8)
            mask.fill(Qt.GlobalColor.transparent)
            
            scaled = self.pixmap.scaled(size - 8, size - 8,
                                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                        Qt.TransformationMode.SmoothTransformation)
            painter.setClipRegion(painter.clipRegion())
            painter.drawPixmap(4, 4, scaled)


class UserPanel(QFrame):
    """用户信息面板"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("userPanel")
        self._setup_ui()
        self._setup_style()
        
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # 标题
        header = QLabel("● 用户信息")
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
        body_layout.setContentsMargins(14, 10, 14, 10)
        body_layout.setSpacing(12)
        
        # 头像区
        profile = QHBoxLayout()
        self.avatar = AvatarWidget(60)
        profile.addWidget(self.avatar)
        
        info = QVBoxLayout()
        self.name_label = QLabel("Subject-007")
        self.name_label.setStyleSheet("""
            color: #ffffff;
            font-size: 16px;
            letter-spacing: 1px;
        """)
        info.addWidget(self.name_label)
        
        self.role_label = QLabel("已连接 / ACTIVE")
        self.role_label.setStyleSheet("""
            color: #00e5f5;
            background-color: rgba(0, 229, 245, 0.15);
            padding: 2px 6px;
            border-radius: 4px;
            font-size: 11px;
        """)
        self.role_label.setFixedWidth(100)
        info.addWidget(self.role_label)
        
        profile.addLayout(info)
        profile.addStretch()
        body_layout.addLayout(profile)
        
        # 状态行
        self.stats = {}
        stats_data = [
            ('status', '设备状态', 'ONLINE', '#00ff00'),
            ('hr', '心率 (BPM)', '--', '#00e5f5'),
            ('spo2', '血氧饱和度', '--', '#00e5f5'),
            ('temp', '体温 (°C)', '--', '#00e5f5'),
            ('delay', '连接延迟', '--', '#00e5f5'),
        ]
        
        for key, label, value, color in stats_data:
            row = QFrame()
            row.setStyleSheet("""
                background-color: rgba(0, 12, 22, 0.5);
                border: 1px solid rgba(0, 200, 220, 0.1);
                border-radius: 6px;
                padding: 8px 10px;
            """)
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(10, 8, 10, 8)
            
            lbl = QLabel(label)
            lbl.setStyleSheet("color: #ffffff; font-size: 12px;")
            row_layout.addWidget(lbl)
            
            row_layout.addStretch()
            
            val = QLabel(value)
            val.setStyleSheet(f"""
                color: {color};
                font-family: 'Courier New', monospace;
                font-size: 14px;
            """)
            row_layout.addWidget(val)
            
            self.stats[key] = val
            body_layout.addWidget(row)
            
        body_layout.addStretch()
        layout.addWidget(body, stretch=1)
        
    def _setup_style(self):
        self.setStyleSheet("""
            QFrame#userPanel {
                background-color: rgba(6, 14, 28, 0.92);
                border: 1px solid rgba(0, 200, 220, 0.22);
                border-radius: 14px;
            }
        """)
        
    # === 数据接口 ===
    
    def set_heart_rate(self, value):
        self.stats['hr'].setText(str(value))
        
    def set_spo2(self, value):
        self.stats['spo2'].setText(f"{value}%")
        
    def set_temperature(self, value):
        self.stats['temp'].setText(f"{value}°C")
        
    def set_delay(self, value):
        self.stats['delay'].setText(f"{value}ms")
        
    def set_status(self, online=True):
        if online:
            self.stats['status'].setText("ONLINE")
            self.stats['status'].setStyleSheet("""
                color: #00ff00;
                font-family: 'Courier New', monospace;
                font-size: 14px;
            """)
        else:
            self.stats['status'].setText("OFFLINE")
            self.stats['status'].setStyleSheet("""
                color: #ff4444;
                font-family: 'Courier New', monospace;
                font-size: 14px;
            """)