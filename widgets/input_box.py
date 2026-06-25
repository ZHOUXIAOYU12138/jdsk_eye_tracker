# -*- coding: utf-8 -*-
"""
拼音输入框组件
"""

from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                                QFrame, QPushButton, QSizePolicy, QTextEdit)
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QFont


class CandidateButton(QPushButton):
    """候选字按钮"""
    
    def __init__(self, text, index, parent=None):
        super().__init__(text, parent)
        self.index = index
        self.setMinimumWidth(50)
        self.setStyleSheet("""
            QPushButton {
                background-color: rgba(0, 200, 220, 0.05);
                border: 1.5px solid rgba(0, 200, 220, 0.18);
                border-radius: 6px;
                color: #aaaaaa;
                font-size: 18px;
                padding: 2px 12px;
            }
            QPushButton:hover {
                background-color: rgba(0, 200, 220, 0.1);
                color: #ffffff;
            }
        """)
        
    def set_active(self, active):
        if active:
            self.setStyleSheet("""
                QPushButton {
                    background-color: rgba(0, 229, 245, 0.22);
                    border: 1.5px solid #00e5f5;
                    border-radius: 6px;
                    color: #00e5f5;
                    font-size: 18px;
                    padding: 2px 12px;
                }
            """)
        else:
            self.setStyleSheet("""
                QPushButton {
                    background-color: rgba(0, 200, 220, 0.05);
                    border: 1.5px solid rgba(0, 200, 220, 0.18);
                    border-radius: 6px;
                    color: #aaaaaa;
                    font-size: 18px;
                    padding: 2px 12px;
                }
                QPushButton:hover {
                    background-color: rgba(0, 200, 220, 0.1);
                    color: #ffffff;
                }
            """)


class InputBox(QFrame):
    """拼音输入框"""
    
    candidate_selected = Signal(str, int)  # 选中的候选字, 索引
    pinyin_changed = Signal(str)  # 拼音变化
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("inputBox")
        # 压缩高度使其更紧凑 (320 -> 250)，防止轮盘出界
        self.setFixedSize(640, 250)
        
        self.input_text = ""
        self.pinyin_buffer = ""
        self.candidates = []
        self.scan_mode = False
        self.scan_index = 0
        
        # 候选词扫描定时器
        self.scan_timer = QTimer()
        self.scan_timer.timeout.connect(self._scan_next)
        self.scan_interval = 800
        
        # AI文本自动滚动定时器
        self.ai_scroll_timer = QTimer()
        self.ai_scroll_timer.timeout.connect(self._auto_scroll_ai_output)
        self.scroll_pause = 0  # 滚动停顿计数器
        
        self._setup_ui()
        self._setup_style()
        
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        # 减小边距和间距，使内容更紧凑
        layout.setContentsMargins(14, 6, 14, 6)
        layout.setSpacing(2)
        
        # 标题
        self.label = QLabel("▶ 拼音输入终端 / PINYIN INPUT")
        self.label.setStyleSheet("""
            color: #00e5f5;
            font-size: 12px;
            font-weight: bold;
            letter-spacing: 2px;
        """)
        layout.addWidget(self.label)
        
        # 输入内容
        input_row = QHBoxLayout()
        self.input_label = QLabel()
        self.input_label.setStyleSheet("""
            color: #ffffff;
            font-size: 24px;
            font-weight: bold;
            letter-spacing: 1px;
        """)
        self.input_label.setMinimumHeight(30)
        input_row.addWidget(self.input_label)
        
        # 光标
        self.cursor = QLabel()
        self.cursor.setFixedSize(3, 22)
        self.cursor.setStyleSheet("background-color: #00e5f5;")
        input_row.addWidget(self.cursor)
        input_row.addStretch()
        layout.addLayout(input_row)
        
        # 光标闪烁
        self.cursor_timer = QTimer()
        self.cursor_timer.timeout.connect(self._blink_cursor)
        self.cursor_timer.start(500)
        self.cursor_visible = True
        
        # 拼音行
        self.pinyin_row = QHBoxLayout()
        pinyin_label = QLabel("拼音:")
        pinyin_label.setStyleSheet("color: rgba(255,255,255,0.5); font-size: 12px;")
        self.pinyin_row.addWidget(pinyin_label)
        
        self.pinyin_text = QLabel()
        self.pinyin_text.setStyleSheet("""
            color: #ffffff;
            font-size: 16px;
            letter-spacing: 2px;
            margin-left: 4px;
        """)
        self.pinyin_row.addWidget(self.pinyin_text)
        
        self.pinyin_cursor = QLabel()
        self.pinyin_cursor.setFixedSize(2, 14)
        self.pinyin_cursor.setStyleSheet("background-color: #00e5f5;")
        self.pinyin_row.addWidget(self.pinyin_cursor)
        self.pinyin_row.addStretch()
        
        pinyin_widget = QWidget()
        pinyin_widget.setLayout(self.pinyin_row)
        
        sp = pinyin_widget.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        pinyin_widget.setSizePolicy(sp)
        pinyin_widget.setVisible(False)
        
        self.pinyin_widget = pinyin_widget
        layout.addWidget(pinyin_widget)
        
        # 候选栏
        self.candidate_frame = QFrame()
        self.candidate_frame.setObjectName("candidateBar")
        # 候选栏高度调整为 54，既能看清字又省空间
        self.candidate_frame.setFixedHeight(54) 
        self.candidate_frame.setStyleSheet("""
            QFrame#candidateBar {
                background-color: rgba(0, 12, 22, 0.5);
                border: 1px solid rgba(0, 200, 220, 0.12);
                border-radius: 8px;
                padding: 4px 6px;
            }
        """)
        self.candidate_layout = QHBoxLayout(self.candidate_frame)
        self.candidate_layout.setContentsMargins(6, 4, 6, 4)
        self.candidate_layout.setSpacing(6)
        
        self.placeholder = QLabel("输入拼音字母以显示候选字")
        self.placeholder.setStyleSheet("color: rgba(255,255,255,0.25); font-size: 12px;")
        self.candidate_layout.addWidget(self.placeholder)
        self.candidate_layout.addStretch()
        
        layout.addWidget(self.candidate_frame)
        
        # 状态信息
        self.sub_info = QLabel("系统就绪，通过眼动轮盘输入拼音字母")
        self.sub_info.setStyleSheet("color: rgba(255,255,255,0.5); font-size: 11px;")
        layout.addWidget(self.sub_info)
        
        # AI 输出区域
        self.ai_frame = QFrame()
        self.ai_frame.setStyleSheet("""
            background-color: rgba(0, 229, 245, 0.05);
            border: 1px solid rgba(0, 229, 245, 0.2);
            border-radius: 6px;
        """)
        ai_layout = QVBoxLayout(self.ai_frame)
        ai_layout.setContentsMargins(8, 4, 8, 4)
        ai_layout.setSpacing(2)
        
        ai_title = QLabel("🤖 AI 助手回复:")
        ai_title.setStyleSheet("color: #00e5f5; font-size: 11px; font-weight: bold;")
        ai_layout.addWidget(ai_title)
        
        self.ai_output = QTextEdit()
        self.ai_output.setReadOnly(True)
        self.ai_output.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.ai_output.setPlaceholderText("等待 AI 输出...")
        # 隐藏滚动条以保持界面整洁，但保留滚动功能
        self.ai_output.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.ai_output.setStyleSheet("""
            QTextEdit {
                background-color: transparent;
                border: none;
                color: #ffffff;
                font-size: 13px;
                line-height: 1.4;
            }
        """)
        ai_layout.addWidget(self.ai_output)
        
        layout.addWidget(self.ai_frame, stretch=1)
        
        self.candidate_buttons = []
        
    def _setup_style(self):
        self.setStyleSheet("""
            QFrame#inputBox {
                background-color: rgba(6, 14, 28, 0.95);
                border: 2px solid rgba(0, 229, 245, 0.4);
                border-radius: 16px;
            }
        """)
        
    def _blink_cursor(self):
        self.cursor_visible = not self.cursor_visible
        opacity = "1" if self.cursor_visible else "0"
        self.cursor.setStyleSheet(f"background-color: #00e5f5; opacity: {opacity};")
        self.cursor.setVisible(self.cursor_visible)
        self.pinyin_cursor.setVisible(self.cursor_visible)
        
    def _scan_next(self):
        if not self.scan_mode or not self.candidates:
            return
        self.scan_index = (self.scan_index + 1) % len(self.candidates)
        self._update_candidate_highlight()
        
    def _update_candidate_highlight(self):
        for i, btn in enumerate(self.candidate_buttons):
            btn.set_active(self.scan_mode and i == self.scan_index)
            
    def _clear_candidates_ui(self):
        for btn in self.candidate_buttons:
            self.candidate_layout.removeWidget(btn)
            btn.deleteLater()
        self.candidate_buttons.clear()
        
    def _on_candidate_clicked(self, index):
        if 0 <= index < len(self.candidates):
            char = self.candidates[index]
            self.candidate_selected.emit(char, index)

    def _auto_scroll_ai_output(self):
        """处理AI输出框的自动平滑滚动"""
        bar = self.ai_output.verticalScrollBar()
        
        # 如果内容很少，不需要滚动，直接停止定时器
        if bar.maximum() <= 0:
            self.ai_scroll_timer.stop()
            return
            
        # 如果处于停顿状态，递减计数器
        if self.scroll_pause > 0:
            self.scroll_pause -= 1
            return
            
        # 向下滚动 1 像素
        if bar.value() < bar.maximum():
            bar.setValue(bar.value() + 1)
        else:
            # 到底部了，停顿 80 个周期 (约 4 秒)
            self.scroll_pause = 80
            # 停顿结束后，重置回顶部
            bar.setValue(0)
            
    # === 公共接口 ===
    
    def set_input_text(self, text):
        self.input_text = text
        self.input_label.setText(text)
        
    def append_input(self, char):
        self.input_text += char
        self.input_label.setText(self.input_text)
        
    def delete_last(self):
        if self.pinyin_buffer:
            self.pinyin_buffer = self.pinyin_buffer[:-1]
            self.pinyin_text.setText(self.pinyin_buffer)
            self.pinyin_widget.setVisible(bool(self.pinyin_buffer))
            self.pinyin_changed.emit(self.pinyin_buffer)
        elif self.input_text:
            self.input_text = self.input_text[:-1]
            self.input_label.setText(self.input_text)
            
    def clear_all(self):
        if self.pinyin_buffer:
            self.pinyin_buffer = ""
            self.pinyin_text.setText("")
            self.pinyin_widget.setVisible(False)
            self.set_candidates([])
        else:
            self.input_text = ""
            self.input_label.setText("")
            
    def add_pinyin(self, char):
        self.pinyin_buffer += char.lower()
        self.pinyin_text.setText(self.pinyin_buffer)
        self.pinyin_widget.setVisible(True)
        self.pinyin_changed.emit(self.pinyin_buffer)
        
    def clear_pinyin(self):
        self.pinyin_buffer = ""
        self.pinyin_text.setText("")
        self.pinyin_widget.setVisible(False)
        
    def set_candidates(self, candidates):
        self.candidates = candidates
        self._clear_candidates_ui()
        
        if not candidates:
            self.placeholder.setVisible(True)
            if self.pinyin_buffer:
                self.placeholder.setText("无匹配候选词")
            else:
                self.placeholder.setText("输入拼音字母以显示候选字")
            return
            
        self.placeholder.setVisible(False)
        
        for i, char in enumerate(candidates):
            btn = CandidateButton(char, i)
            btn.clicked.connect(lambda checked, idx=i: self._on_candidate_clicked(idx))
            self.candidate_layout.insertWidget(i, btn)
            self.candidate_buttons.append(btn)
            
        self._update_candidate_highlight()
        
    def start_scan(self):
        if not self.candidates:
            return
        self.scan_mode = True
        self.scan_index = 0
        self._update_candidate_highlight()
        self.scan_timer.start(self.scan_interval)
        
        self.candidate_frame.setStyleSheet("""
            QFrame#candidateBar {
                background-color: rgba(0, 12, 22, 0.5);
                border: 1px solid rgba(0, 229, 245, 0.6);
                border-radius: 8px;
                padding: 4px 6px;
            }
        """)
        
    def stop_scan(self):
        self.scan_mode = False
        self.scan_index = 0
        self.scan_timer.stop()
        self._update_candidate_highlight()
        
        self.candidate_frame.setStyleSheet("""
            QFrame#candidateBar {
                background-color: rgba(0, 12, 22, 0.5);
                border: 1px solid rgba(0, 200, 220, 0.12);
                border-radius: 8px;
                padding: 4px 6px;
            }
        """)
        
    def select_current(self):
        if self.scan_mode and self.candidates:
            self._on_candidate_clicked(self.scan_index)
            
    def set_sub_info(self, text):
        self.sub_info.setText(text)
        
    def get_input_text(self):
        return self.input_text
        
    def get_pinyin(self):
        return self.pinyin_buffer
        
    def set_ai_output(self, text):
        """设置AI输出文本，并启动自动平滑滚动"""
        self.ai_output.setPlainText(text)
        
        # 强制刷新UI以计算正确的滚动条最大值
        self.ai_output.document().adjustSize()
        
        bar = self.ai_output.verticalScrollBar()
        bar.setValue(0)  # 每次新消息都从顶部开始
        
        # 如果内容超出了显示范围，启动平滑滚动
        if bar.maximum() > 0:
            self.scroll_pause = 40  # 在顶部停留 40 个周期 (约 2 秒) 再开始滚动
            if not self.ai_scroll_timer.isActive():
                self.ai_scroll_timer.start(50)  # 每 50 毫秒滚动一次
        else:
            self.ai_scroll_timer.stop()