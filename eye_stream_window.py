# -*- coding: utf-8 -*-
"""
P-CR 眼动视频流独立窗口（标准窗口框架 + ROI 框选）

功能：
  - 使用系统标准窗口标题栏（可拖动、可缩放）
  - 始终置顶，不抢焦点
  - 默认放置在屏幕左下角
  - 按 R 键后在视频区拖框选定 ROI，通过回调通知 PCR 控制器
"""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt, QPoint, QRect, QSize, Signal
from PySide6.QtGui  import QPixmap, QImage
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel,
    QApplication, QRubberBand, QSizePolicy,
)

# ── 窗口默认尺寸 / 最小尺寸 ──────────────────────────────────────
DEFAULT_W = 480
DEFAULT_H = 520
TITLE_H   = 26      # 标题栏高度（拖动区域）
MIN_W     = 280
MIN_H     = 320


# ============================================================
#  内部：带 ROI 框选能力的视频 Label
# ============================================================

class _VideoLabel(QLabel):
    """
    视频帧显示标签。
    
    进入 ROI 框选模式后（start_roi_selection()），
    用鼠标拖出矩形即可定义 ROI；松开后通过 Signal 通知外部。
    坐标自动从 label 显示坐标系换算回原始帧坐标系。
    """

    roi_selected = Signal(int, int, int, int)   # x, y, w, h（帧坐标）

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(MIN_W - 8, 100)
        self.setStyleSheet(
            "background-color: #0a1020;"
            "border: 1px solid #1a2a40;"
            "color: #445566; font-size: 10px;"
        )
        self.setText("等待摄像头…")

        self._roi_mode    = False
        self._roi_origin: Optional[QPoint] = None
        self._rubber:     Optional[QRubberBand] = None

        # 坐标映射用：帧原始尺寸 + pixmap 在 label 内的实际矩形
        self._frame_w  = 640
        self._frame_h  = 480
        self._pix_rect = QRect()

    # ------------------------------------------------------------------
    #  公开接口
    # ------------------------------------------------------------------

    def display_frame(self, qimage: QImage) -> None:
        """显示一帧，自动缩放到 label 当前尺寸并记录坐标映射信息。"""
        fw, fh = qimage.width(), qimage.height()
        lw, lh = self.width(), self.height()

        pix = QPixmap.fromImage(qimage).scaled(
            lw, lh,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        pw, ph = pix.width(), pix.height()
        # 记录 pixmap 在 label 内居中后的矩形，供坐标换算用
        self._frame_w  = fw
        self._frame_h  = fh
        self._pix_rect = QRect((lw - pw) // 2, (lh - ph) // 2, pw, ph)
        self.setPixmap(pix)

    def start_roi_selection(self) -> None:
        """进入 ROI 框选模式，光标变十字。"""
        self._roi_mode   = True
        self._roi_origin = None
        self.setCursor(Qt.CursorShape.CrossCursor)
        if self._rubber is None:
            self._rubber = QRubberBand(QRubberBand.Shape.Rectangle, self)

    # ------------------------------------------------------------------
    #  内部：坐标换算
    # ------------------------------------------------------------------

    def _label_to_frame(self, lx: int, ly: int) -> tuple[int, int]:
        """label 像素坐标 → 原始帧像素坐标（带边界裁剪）。"""
        if self._pix_rect.width() <= 0 or self._pix_rect.height() <= 0:
            return lx, ly
        rx = (lx - self._pix_rect.x()) / self._pix_rect.width()
        ry = (ly - self._pix_rect.y()) / self._pix_rect.height()
        rx = max(0.0, min(1.0, rx))
        ry = max(0.0, min(1.0, ry))
        return int(rx * self._frame_w), int(ry * self._frame_h)

    # ------------------------------------------------------------------
    #  鼠标事件（仅在 ROI 模式下接管）
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if self._roi_mode and event.button() == Qt.MouseButton.LeftButton:
            self._roi_origin = event.pos()
            if self._rubber is None:
                self._rubber = QRubberBand(QRubberBand.Shape.Rectangle, self)
            self._rubber.setGeometry(QRect(self._roi_origin, QSize()))
            self._rubber.show()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._roi_mode and self._roi_origin is not None:
            self._rubber.setGeometry(
                QRect(self._roi_origin, event.pos()).normalized()
            )
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if (self._roi_mode
                and self._roi_origin is not None
                and event.button() == Qt.MouseButton.LeftButton):
            rect = QRect(self._roi_origin, event.pos()).normalized()
            self._rubber.hide()
            self._roi_mode   = False
            self._roi_origin = None
            self.setCursor(Qt.CursorShape.ArrowCursor)

            if rect.width() > 5 and rect.height() > 5:
                x1, y1 = self._label_to_frame(rect.left(),  rect.top())
                x2, y2 = self._label_to_frame(rect.right(), rect.bottom())
                self.roi_selected.emit(x1, y1, max(1, x2 - x1), max(1, y2 - y1))
        else:
            super().mouseReleaseEvent(event)


# ============================================================
#  主窗口：EyeStreamWindow
# ============================================================

class EyeStreamWindow(QWidget):
    """
    眼动视频流细条窗口。

    对外接口：
        set_frame(qimage)              推送一帧
        set_status(text, ok)           更新追踪状态
        set_roi_callback(fn)           注册 ROI 回调 fn(x, y, w, h)
        start_roi_selection()          触发视频区框选模式
    """

    def __init__(self, parent=None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Window
            | Qt.WindowType.WindowStaysOnTopHint,
        )
        self.setWindowTitle("P-CR 视频流")
        # 不抢焦点，标定快捷键（C/Space/X/R）对主窗口仍然有效
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMinimumSize(MIN_W, MIN_H)

        self._roi_callback: Optional[Callable[[int, int, int, int], None]] = None

        self._build_ui()
        self._place_default()

    # ------------------------------------------------------------------
    #  UI 构建
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.setStyleSheet("""
            QWidget {
                background-color: #080c18;
                color: #ccddee;
                font-family: 'Courier New', monospace;
            }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        # 视频标签（可展开）
        self._video = _VideoLabel()
        self._video.roi_selected.connect(self._on_roi_from_label)
        root.addWidget(self._video, stretch=1)

        # ROI 模式提示标签（平时隐藏）
        self._roi_hint = QLabel("🖱  拖动框选眼部区域 →  ROI")
        self._roi_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._roi_hint.setStyleSheet(
            "color: #ffcc00; font-size: 10px; background: rgba(60,50,0,0.6);"
            "border: 1px solid #ffcc00; border-radius: 3px; padding: 2px;"
        )
        self._roi_hint.setVisible(False)
        root.addWidget(self._roi_hint)

        # 状态指示灯 + 主状态文字
        self._dot = QLabel("●  P-CR: 等待启动")
        self._dot.setStyleSheet("font-size: 11px; color: #888888; padding: 2px 0;")
        root.addWidget(self._dot)

        # 状态详情（多行）
        self._detail = QLabel("")
        self._detail.setWordWrap(True)
        self._detail.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._detail.setStyleSheet(
            "font-size: 9px; color: #556677; padding: 0 2px;"
        )
        self._detail.setMinimumHeight(36)
        root.addWidget(self._detail)

    def _place_default(self) -> None:
        """初始放置在屏幕左下角。"""
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(DEFAULT_W, DEFAULT_H)
            self.move(0, 200)
            return
        sg = screen.availableGeometry()
        w = min(DEFAULT_W, sg.width() // 3)
        h = min(DEFAULT_H, sg.height() // 2)
        self.resize(w, h)
        # 左下角，留 10px 底边距
        self.move(sg.x(), sg.y() + sg.height() - h - 10)

    # ------------------------------------------------------------------
    #  公开接口
    # ------------------------------------------------------------------

    def set_frame(self, qimage: QImage) -> None:
        """推送一帧摄像头画面。"""
        self._video.display_frame(qimage)

    def set_status(self, text: str, ok: bool) -> None:
        """更新追踪状态（绿色=正常，红色=LOST/未标定）。"""
        color = "#00ff88" if ok else "#ff4444"
        self._dot.setStyleSheet(f"font-size: 11px; color: {color}; padding: 2px 0;")
        lines  = text.split("|")
        self._dot.setText("●  " + lines[0].strip())
        self._detail.setText("\n".join(l.strip() for l in lines[1:]))

    def set_roi_callback(self, fn: Callable[[int, int, int, int], None]) -> None:
        """注册 ROI 回调，框选完成后调用 fn(x, y, w, h)。"""
        self._roi_callback = fn

    def start_roi_selection(self) -> None:
        """进入 ROI 框选模式（由主窗口 R 键触发）。"""
        self._roi_hint.setVisible(True)
        self._video.start_roi_selection()

    # ------------------------------------------------------------------
    #  内部：ROI 框选完成
    # ------------------------------------------------------------------

    def _on_roi_from_label(self, x: int, y: int, w: int, h: int) -> None:
        self._roi_hint.setVisible(False)
        if self._roi_callback is not None:
            self._roi_callback(x, y, w, h)