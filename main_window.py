# -*- coding: utf-8 -*-
"""
主窗口
"""

import math
import subprocess
from datetime import datetime
from PySide6.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
                                QLabel, QFrame, QSpacerItem, QSizePolicy)
from PySide6.QtCore import Qt, QTimer, Signal, QEvent

from PySide6.QtGui import QFont, QPainter, QColor, QPen, QRadialGradient, QBrush

from widgets import EMGPanel, EyeWheel, CameraPanel, UserPanel, EEGPanel, InputBox
from data_dict import PINYIN_DICT, ASSOC_DICT

class GridBackground(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_StaticContents)   # 内容静态，减少不必要重绘
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(QPen(QColor(0, 200, 220, 6), 0.5))
        grid_size = 36
        
        for x in range(0, self.width(), grid_size):
            painter.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), grid_size):
            painter.drawLine(0, y, self.width(), y)
            
        painter.setPen(Qt.PenStyle.NoPen)
        gradient = QRadialGradient(self.width() / 2, self.height() / 2, 
                                   max(self.width(), self.height()) / 2)
        gradient.setColorAt(0, QColor(0, 0, 0, 0))
        gradient.setColorAt(0.4, QColor(0, 0, 0, 0))
        gradient.setColorAt(1, QColor(4, 6, 14, 153))
        painter.setBrush(QBrush(gradient))
        painter.drawRect(self.rect())


class MainWindow(QMainWindow):
    """主窗口"""
    
    data_received = Signal(dict)
    
    def __init__(self, q_llm_req, q_eye_cmd=None):
        super().__init__()
        self.q_llm_req = q_llm_req
        self.q_eye_cmd = q_eye_cmd
        self.pcr_controller = None  # 由 main.py 注入 PCRUIController
        self.setWindowTitle("多模态拼音眼动输入终端 v3.1 (PySide6)")
        self.setMinimumSize(1600, 960) 
        
        # 校准状态
        self.is_calibrating = False
        self.calib_step = 0
        self.calib_raw_pts = []
        self.calib_screen_pts = []
        self.current_gaze_raw = (0, 0)
        
        # 扫描状态标志位，用于冻结轮盘
        self.is_scanning = False
        
        self._setup_ui()
        self._setup_connections()
        self._setup_timers()

        # 在应用级别安装事件过滤器，确保校准快捷键（C/Space/X）
        # 不会被子控件（如 QTextEdit）吞掉
        from PySide6.QtWidgets import QApplication
        QApplication.instance().installEventFilter(self)
        
    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        central.setStyleSheet("background-color: #080c18;")
        
        self.grid_bg = GridBackground(central)
        
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        header = self._create_header()
        main_layout.addWidget(header)
        
        content = QWidget()
        content_layout = QHBoxLayout(content)
        content_layout.setContentsMargins(12, 12, 12, 12)
        content_layout.setSpacing(12)
        
        # 左栏
        left_col = QWidget()
        left_col.setFixedWidth(380)
        left_layout = QVBoxLayout(left_col)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(12)
        
        self.emg_panel = EMGPanel()
        left_layout.addWidget(self.emg_panel, stretch=6)
        
        self.cam_panel = CameraPanel()
        left_layout.addWidget(self.cam_panel, stretch=4)
        
        content_layout.addWidget(left_col)
        
        # 中栏
        mid_col = QWidget()
        mid_layout = QVBoxLayout(mid_col)
        mid_layout.setContentsMargins(0, 0, 0, 0)
        mid_layout.setSpacing(12)
        mid_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        
        mid_layout.addStretch()
        
        self.input_box = InputBox()
        mid_layout.addWidget(self.input_box, alignment=Qt.AlignmentFlag.AlignHCenter)
        
        self.breadcrumb = QLabel("主菜单（C：轮盘分区校准，空格：采样，X：取消）")
        self.breadcrumb.setStyleSheet("color: #00e5f5; font-size: 13px; font-weight: bold;")
        self.breadcrumb.setFixedWidth(640)
        mid_layout.addWidget(self.breadcrumb, alignment=Qt.AlignmentFlag.AlignHCenter)
        
        self.eye_wheel = EyeWheel()
        mid_layout.addWidget(self.eye_wheel, alignment=Qt.AlignmentFlag.AlignHCenter)
        
        status_bar = self._create_status_bar()
        mid_layout.addWidget(status_bar, alignment=Qt.AlignmentFlag.AlignHCenter)
        
        mid_layout.addStretch()
        
        content_layout.addWidget(mid_col, stretch=1)
        
        # 右栏
        right_col = QWidget()
        right_col.setFixedWidth(380)
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(12)
        
        self.user_panel = UserPanel()
        right_layout.addWidget(self.user_panel, stretch=4)
        
        self.eeg_panel = EEGPanel()
        right_layout.addWidget(self.eeg_panel, stretch=6)
        
        content_layout.addWidget(right_col)
        main_layout.addWidget(content, stretch=1)
        
    def _create_header(self):
        header = QFrame()
        header.setFixedHeight(44)
        header.setStyleSheet("background-color: rgba(4, 10, 22, 0.85); border-bottom: 1px solid rgba(0, 200, 220, 0.3);")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(20, 0, 20, 0)
        
        title = QLabel("▤ 多模态拼音眼动输入终端 v3.1 (PySide6)")
        title.setStyleSheet("color: #00e5f5; font-size: 16px; font-weight: bold; letter-spacing: 2px;")
        layout.addWidget(title)
        layout.addStretch()
        
        self.date_label = QLabel()
        self.time_label = QLabel()
        self.ws_status = QLabel("● OFFLINE")
        
        for lbl in [self.date_label, self.time_label]:
            lbl.setStyleSheet("color: #ffffff; font-size: 13px; font-family: 'Courier New', monospace;")
            layout.addWidget(lbl)
            layout.addSpacing(18)
            
        self.ws_status.setStyleSheet("color: #ff4444; font-size: 13px; font-family: 'Courier New', monospace;")
        layout.addWidget(self.ws_status)
        return header
        
    def _create_status_bar(self):
        bar = QWidget()
        bar.setFixedSize(640, 40)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(6, 4, 6, 8)
        layout.setSpacing(14)
        
        self.status_text = QLabel("系统就绪")
        self.status_text.setStyleSheet("color: #ffffff; font-size: 12px; font-weight: bold;")
        layout.addWidget(self.status_text)
        
        self.scan_indicator = QLabel("● 扫描中 · 肌电确认")
        self.scan_indicator.setStyleSheet("""
            color: #ffc800; font-size: 12px; background-color: rgba(255, 200, 0, 0.12);
            border: 1px solid rgba(255, 200, 0, 0.4); border-radius: 12px; padding: 2px 10px;
        """)
        sp = self.scan_indicator.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self.scan_indicator.setSizePolicy(sp)
        self.scan_indicator.setVisible(False)
        layout.addWidget(self.scan_indicator)
        
        layout.addStretch()
        
        layout.addWidget(QLabel("焦点：", styleSheet="color: #ffffff; font-size: 12px;"))
        self.focus_text = QLabel("—")
        self.focus_text.setStyleSheet("color: #00e5f5; font-weight: bold; font-size: 12px;")
        layout.addWidget(self.focus_text)
        
        layout.addSpacing(10)
        layout.addWidget(QLabel("模式：", styleSheet="color: #ffffff; font-size: 12px;"))
        self.mode_text = QLabel("主菜单")
        self.mode_text.setStyleSheet("color: #00e5f5; font-weight: bold; font-size: 12px;")
        layout.addWidget(self.mode_text)
        
        return bar
        
    def _setup_connections(self):
        self.eye_wheel.segment_hovered.connect(self._on_segment_hovered)
        self.eye_wheel.segment_clicked.connect(self._on_segment_clicked)
        self.eye_wheel.center_clicked.connect(self._on_center_clicked)
        self.input_box.candidate_selected.connect(self._on_candidate_selected)
        self.input_box.pinyin_changed.connect(self._on_pinyin_changed)
        
    def _setup_timers(self):
        self.time_timer = QTimer()
        self.time_timer.setTimerType(Qt.TimerType.CoarseTimer)    # 1s 时钟，粗精度够用
        self.time_timer.timeout.connect(self._update_time)
        self.time_timer.start(1000)
        self._update_time()
        
        self.refresh_timer = QTimer()
        self.refresh_timer.setTimerType(Qt.TimerType.PreciseTimer) # 60fps 需要精确计时
        self.refresh_timer.timeout.connect(self._refresh_ui)
        self.refresh_timer.start(16)   # ~62.5fps（原 50ms/20fps）
        
    def _update_time(self):
        now = datetime.now()
        self.date_label.setText(now.strftime("%Y-%m-%d"))
        self.time_label.setText(now.strftime("%H:%M:%S"))
        
    def _refresh_ui(self):
        self.emg_panel.main_canvas.update()
        self.emg_panel.rms_canvas.update()
        self.emg_panel.fft_canvas.update()
        if hasattr(self, 'eeg_panel') and hasattr(self.eeg_panel, 'raw_canvas'):
            self.eeg_panel.raw_canvas.update()
            
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'grid_bg'):
            self.grid_bg.setGeometry(self.centralWidget().rect())

    # --- P-CR 轮盘分区校准 ---
    def set_pcr_controller(self, controller):
        self.pcr_controller = controller

    def on_pcr_status(self, text, ok=False):
        color = "#00ff88" if ok else "#ffcc00"
        self.status_text.setText(text)
        self.breadcrumb.setText(text)
        self.breadcrumb.setStyleSheet(
            f"color: {color}; font-size: 13px; font-weight: bold;"
        )

    def eventFilter(self, obj, event):
        """
        应用级事件过滤器。
        校准快捷键（C / Space / X）在此处截获，
        避免被 QTextEdit 等子控件消费。
        """
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()

            # --- 空格：仅在校准采样阶段拦截 ---
            if key == Qt.Key.Key_Space:
                if self.pcr_controller and self.pcr_controller.is_calibrating:
                    self.pcr_controller.capture_current_target()
                    return True           # 已处理，不再下发

            # --- X：仅在校准阶段拦截 ---
            if key == Qt.Key.Key_X:
                if self.pcr_controller and self.pcr_controller.is_calibrating:
                    self.pcr_controller.cancel_calibration()
                    return True

            # --- R：ROI 框选（非校准、非扫描时可用）---
            if key == Qt.Key.Key_R:
                if (self.pcr_controller
                        and not self.pcr_controller.is_calibrating
                        and not self.is_scanning):
                    self.pcr_controller.start_roi_selection()
                    return True

            # --- C：启动校准（仅在非扫描、非校准中触发，避免打字冲突） ---
            if key == Qt.Key.Key_C:
                if (self.pcr_controller
                        and not self.pcr_controller.is_calibrating
                        and not self.is_scanning):
                    self.pcr_controller.start_wheel_calibration()
                    return True

        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        # 校准快捷键已在 eventFilter 中处理，此处仅做兜底
        super().keyPressEvent(event)

    def _on_segment_hovered(self, seg):
        if seg:
            self.focus_text.setText(seg.get('lbl', '—'))
            if not self.is_calibrating and not self.is_scanning:
                self.status_text.setText(f"注视：{seg.get('lbl', '—')}")
        else:
            self.focus_text.setText("—")
            if not self.is_calibrating and not self.is_scanning:
                self.status_text.setText("系统就绪")
            
    def _on_segment_clicked(self, seg):
        # 如果正在扫描联想词，屏蔽轮盘的点击事件
        if self.is_scanning:
            return
            
        if self.eye_wheel.mode == 'main':
            lbl = seg.get('lbl', '未知')
            self.mode_text.setText(lbl)
            self.breadcrumb.setText(f"主菜单 / {lbl}")
            self.status_text.setText(f"进入：{lbl}")
        else:
            self._execute_action(seg)
            
    def _on_center_clicked(self):
        if self.is_scanning:
            return
            
        if self.eye_wheel.mode == 'sub':
            self.eye_wheel.go_main()
            self.mode_text.setText("主菜单")
            self.breadcrumb.setText("主菜单")
            self.status_text.setText("返回主菜单")

    def _execute_action(self, seg):
        lbl = seg.get('lbl', '')
        
        if seg.get('isBack') or lbl == '返回':
            self.eye_wheel.go_main()
            self.mode_text.setText("主菜单")
            self.breadcrumb.setText("主菜单")
            self.status_text.setText("已返回主菜单")
            return
            
        char = seg.get('inputChar') or seg.get('char') or seg.get('text')
        
        if char:
            if seg.get('pinyin'):
                self.input_box.add_pinyin(char)
                self.input_box.set_sub_info(f"拼音: {self.input_box.get_pinyin()}")
            else:
                self.input_box.append_input(char)
                self.input_box.set_sub_info(f"已输入: {char}")
                self._update_associations(char)
            self.status_text.setText(f"✓ {char}")
            
        else:
            fn = seg.get('fn') or seg.get('action')
            if fn == 'delete' or lbl == '删除':
                self.input_box.delete_last()
                self.status_text.setText("✓ 删除")
            elif fn == 'clear' or lbl == '清空':
                self.input_box.clear_all()
                self.status_text.setText("✓ 清除")
            elif fn == 'space' or lbl == '空格':
                self.input_box.append_input(' ')
                self.status_text.setText("✓ 空格")
            elif fn == 'candidates' or lbl == '联想词':
                if self.input_box.candidates:
                    # 【修改】先退回主轮盘
                    self.eye_wheel.go_main()
                    self.mode_text.setText("主菜单")
                    self.breadcrumb.setText("主菜单")
                    
                    # 【修改】然后进入联想词扫描模式，冻结轮盘
                    self.is_scanning = True
                    self.input_box.start_scan()
                    self.scan_indicator.setVisible(True)
                    self.input_box.set_sub_info("⚡ 扫描模式 - 肌电/脑电确认")
                    self.status_text.setText("扫描中…")
                    return  # 提前返回，不要再执行底部的 go_main()
            elif fn == 'speak' or lbl == '朗读':
                text_to_speak = self.input_box.get_input_text()
                if text_to_speak:
                    self.status_text.setText("✓ 正在朗读...")
                    try:
                        script_path = '/home/whitezz/mutlicontrol/shell/speak.sh'
                        subprocess.Popen([script_path, text_to_speak])
                    except Exception as e:
                        self.status_text.setText("✗ 朗读脚本调用失败")
                        print(f"调用朗读脚本失败: {e}")
                else:
                    self.status_text.setText("✗ 朗读失败：输入框为空")
            elif fn == 'ask_ai' or lbl == '问AI':
                text_to_ask = self.input_box.get_input_text()
                if text_to_ask:
                    self.status_text.setText("✓ 正在请求 AI...")
                    self.input_box.set_ai_output("AI 正在思考中，请稍候...")
                    try:
                        self.q_llm_req.put_nowait(text_to_ask)
                    except Exception:
                        pass
                else:
                    self.status_text.setText("✗ 问AI失败：输入框为空")

        # 正常输入完毕后返回主菜单
        self.eye_wheel.go_main()
        self.mode_text.setText("主菜单")
        self.breadcrumb.setText("主菜单")
            
    def _on_ai_response(self, response):
        self.input_box.set_ai_output(response)
        self.status_text.setText("✓ AI 回复完成")
            
    def _on_candidate_selected(self, char, index):
        # 联想词确认选中后，恢复轮盘状态
        self.is_scanning = False
        
        self.input_box.append_input(char)
        self.input_box.clear_pinyin()
        self.input_box.stop_scan()
        self.scan_indicator.setVisible(False)
        self.input_box.set_sub_info(f"✓ 已输入【{char}】")
        self.status_text.setText(f"✓ {char}")
        
        self._update_associations(char)
        
        # 选中后退回轮盘主菜单
        self.eye_wheel.go_main()
        self.mode_text.setText("主菜单")
        self.breadcrumb.setText("主菜单")
        
    def _on_pinyin_changed(self, pinyin):
        if pinyin:
            mock_candidates = self._mock_pinyin_lookup(pinyin)
            self.input_box.set_candidates(mock_candidates)
        else:
            self.input_box.set_candidates([])
            
    def _mock_pinyin_lookup(self, pinyin):
        return PINYIN_DICT.get(pinyin, [])
        
    def _update_associations(self, text):
        if not text:
            return
        last_char = text[-1]
        assocs = ASSOC_DICT.get(last_char, ['的', '了', '是', '我', '在'])
        self.input_box.set_candidates(assocs)
        
    def set_ws_status(self, online):
        if online:
            self.ws_status.setText("● WS ONLINE")
            self.ws_status.setStyleSheet("color: #00ff00; font-size: 13px; font-family: 'Courier New', monospace;")
        else:
            self.ws_status.setText("● OFFLINE")
            self.ws_status.setStyleSheet("color: #ff4444; font-size: 13px; font-family: 'Courier New', monospace;")
            
    def push_emg_raw(self, samples):
        self.emg_panel.push_raw_samples(samples)
        
    def push_emg_rms(self, value):
        self.emg_panel.push_rms(value)
            
    def set_emg_fft(self, magnitudes, max_val=None):
        self.emg_panel.set_fft_data(magnitudes, max_val)
        
    def set_gaze(self, x, y):
        # 记录最新坐标供校准时抓取
        self.current_gaze_raw = (x, y)
        
        # 如果正在扫描联想词，则不更新轮盘视线（冻结焦点）
        if not self.is_scanning:
            self.eye_wheel.set_gaze(x, y, True)
        
    def trigger_click(self):
        # 统一处理触发逻辑：如果在扫描模式，则触发联想词选择；否则触发轮盘点击
        if self.is_scanning:
            if hasattr(self.input_box, 'select_current'):
                self.input_box.select_current()
        else:
            self.eye_wheel.trigger_click()
        
    def set_camera_frame(self, frame_data):
        """兼容旧接口（bytes），不做处理。"""
        pass

    def push_camera_qimage(self, qimage) -> None:
        """
        将 QImage 帧推送到左下角 CameraPanel（nn_gaze 方案使用）。
        依次尝试 CameraPanel 可能具有的显示接口，兼容不同实现。
        """
        try:
            cp = self.cam_panel
            if hasattr(cp, 'display_frame'):
                cp.display_frame(qimage)
            elif hasattr(cp, 'set_frame'):
                cp.set_frame(qimage)
            elif hasattr(cp, 'update_frame'):
                cp.update_frame(qimage)
            elif hasattr(cp, 'setPixmap'):
                from PySide6.QtGui import QPixmap
                from PySide6.QtCore import Qt as _Qt
                w = cp.width() or 320
                h = cp.height() or 240
                pix = QPixmap.fromImage(qimage).scaled(
                    w, h,
                    _Qt.AspectRatioMode.KeepAspectRatio,
                    _Qt.TransformationMode.FastTransformation,
                )
                cp.setPixmap(pix)
        except Exception:
            pass
        
    def set_vitals(self, hr=None, spo2=None, temp=None, delay=None):
        if hr is not None:
            self.user_panel.set_heart_rate(hr)
        if spo2 is not None:
            self.user_panel.set_spo2(spo2)
        if temp is not None:
            self.user_panel.set_temperature(temp)
        if delay is not None:
            self.user_panel.set_delay(delay)
            
    def set_eeg_band(self, band, power):
        self.eeg_panel.set_band_power(band, power)
        
    def push_eeg_wave(self, band, samples):
        self.eeg_panel.push_wave_samples(band, samples)
        
    def set_candidates(self, candidates):
        self.input_box.set_candidates(candidates)