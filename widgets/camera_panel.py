# -*- coding: utf-8 -*-
"""
P-CR 眼动摄像头面板组件
"""

from datetime import datetime

from PySide6.QtWidgets import (
    QFrame,
    QVBoxLayout,
    QLabel,
    QWidget,
    QSizePolicy,
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap, QImage, QPainter, QColor
from PySide6.QtOpenGLWidgets import QOpenGLWidget


class VideoCanvas(QOpenGLWidget):
    """用于显示 P-CR 眼动画面的轻量视频画布。"""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.pixmap = None

        self.setMinimumSize(320, 240)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

    def set_frame_data(self, frame_data):
        """接收 QImage、QPixmap 或 JPEG bytes。"""
        if frame_data is None:
            self.pixmap = None

        elif isinstance(frame_data, QImage):
            if not frame_data.isNull():
                self.pixmap = QPixmap.fromImage(frame_data)

        elif isinstance(frame_data, QPixmap):
            if not frame_data.isNull():
                self.pixmap = frame_data

        elif isinstance(frame_data, bytes):
            pixmap = QPixmap()
            if pixmap.loadFromData(frame_data):
                self.pixmap = pixmap

        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)

        # K1 上关闭平滑，减少 CPU / 软件渲染压力
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            False,
        )

        painter.fillRect(self.rect(), QColor(0, 0, 0))

        if self.pixmap is None or self.pixmap.isNull():
            return

        scaled_pixmap = self.pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )

        x = (self.width() - scaled_pixmap.width()) // 2
        y = (self.height() - scaled_pixmap.height()) // 2

        painter.drawPixmap(x, y, scaled_pixmap)


class CameraPanel(QFrame):
    """主界面左侧的 P-CR 眼动摄像头面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setObjectName("camPanel")

        self._setup_ui()
        self._setup_style()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_timestamp)
        self.timer.start(500)

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # 标题
        self.header_label = QLabel("● P-CR 眼动摄像头")
        self.header_label.setStyleSheet("""
            color: #ffffff;
            font-size: 13px;
            font-weight: bold;
            padding: 10px 14px 6px;
        """)
        layout.addWidget(self.header_label)

        # 视频区域
        self.video_container = QWidget()
        self.video_container.setStyleSheet("background-color: transparent;")

        video_layout = QVBoxLayout(self.video_container)
        video_layout.setContentsMargins(10, 0, 10, 10)
        video_layout.setSpacing(0)

        self.video_canvas = VideoCanvas()
        video_layout.addWidget(self.video_canvas, stretch=1)

        # 底部状态栏
        info_bar = QWidget()
        info_bar.setFixedHeight(28)
        info_bar.setStyleSheet("""
            background-color: rgba(0, 0, 0, 0.60);
            border-radius: 0 0 8px 8px;
        """)

        info_layout = QVBoxLayout(info_bar)
        info_layout.setContentsMargins(10, 4, 10, 4)
        info_layout.setSpacing(0)

        self.delay_info = QLabel("P-CR: 初始化中 | RES: 640×480")
        self.delay_info.setStyleSheet("""
            color: #ffffff;
            font-size: 10px;
            font-weight: bold;
        """)
        info_layout.addWidget(self.delay_info)

        video_layout.addWidget(info_bar)
        layout.addWidget(self.video_container, stretch=1)

        # 左上时间
        self.timestamp_label = QLabel("00:00:00", self.video_canvas)
        self.timestamp_label.setStyleSheet("""
            color: #ffffff;
            font-size: 11px;
            font-weight: bold;
            font-family: 'Courier New', monospace;
            background-color: rgba(0, 0, 0, 0.50);
            padding: 2px 6px;
            border-radius: 4px;
        """)
        self.timestamp_label.move(8, 8)
        self.timestamp_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )

        # 右上 REC
        self.rec_label = QLabel("● REC", self.video_canvas)
        self.rec_label.setStyleSheet("""
            color: #ff4444;
            font-size: 11px;
            font-weight: bold;
            background-color: rgba(0, 0, 0, 0.50);
            padding: 2px 6px;
            border-radius: 4px;
        """)
        self.rec_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )

    def _setup_style(self):
        self.setStyleSheet("""
            QFrame#camPanel {
                background-color: rgba(6, 14, 28, 0.92);
                border: 1px solid rgba(0, 200, 220, 0.22);
                border-radius: 14px;
            }
        """)

    def resizeEvent(self, event):
        super().resizeEvent(event)

        if hasattr(self, "rec_label") and hasattr(self, "video_canvas"):
            self.rec_label.move(
                self.video_canvas.width() - self.rec_label.width() - 8,
                8,
            )

    def _update_timestamp(self):
        now = datetime.now()
        self.timestamp_label.setText(
            f"{now.hour:02d}:{now.minute:02d}:{now.second:02d}"
        )

    def set_frame(self, frame_data, width=640, height=480):
        """
        兼容旧主程序和新 P-CR 控制器。
        frame_data 可为 QImage、QPixmap 或 JPEG bytes。
        """
        self.video_canvas.set_frame_data(frame_data)

    def set_delay(self, delay_ms):
        """兼容原场景摄像头接口。"""
        self.delay_info.setText(
            f"FPS: 30 | RES: 640×480 | Delay: {delay_ms}ms"
        )
        self.delay_info.setStyleSheet("""
            color: #ffffff;
            font-size: 10px;
            font-weight: bold;
        """)

    def set_tracking_status(self, text, ok=False):
        """
        供 pcr_ui_controller.py 调用。
        这是之前缺失的方法。
        """
        if ok:
            color = "#00ff88"
        else:
            color = "#ffcc00"

        self.delay_info.setText(str(text))
        self.delay_info.setStyleSheet(f"""
            color: {color};
            font-size: 10px;
            font-weight: bold;
        """)