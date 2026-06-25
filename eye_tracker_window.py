# -*- coding: utf-8 -*-
"""
眼动追踪调试窗口 - 独立进程运行
"""

import cv2
import numpy as np
import math
import sys
import time
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, 
                               QVBoxLayout, QHBoxLayout, QSlider)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont

from config import Config


class EyeTrackerWindow(QMainWindow):
    def __init__(self, q_gaze=None):
        super().__init__()
        self.q_gaze = q_gaze
        
        self.setWindowTitle("眼动追踪调试界面 (独立进程)")
        self.resize(400, 750)
        self.setStyleSheet("background-color: #080c18; color: white;")

        # 摄像头相关
        self.cap = None
        self.camera_initialized = False
        self.frame_count = 0  # 用于调试
        
        # === 从 Config 读取核心参数 ===
        self.blink_threshold = Config.BLINK_THRESHOLD
        self.bin_tolerance = Config.BIN_TOLERANCE
        self.long_blink_frames = Config.LONG_BLINK_FRAMES
        self.ema_alpha = Config.EMA_ALPHA
        self.deadzone_x = Config.DEADZONE_X
        self.max_pupil_offset = Config.MAX_PUPIL_OFFSET
        self.instant_reset_thresh = Config.INSTANT_RESET_THRESH
        
        self.pupil_center_ref = None
        self.smoothed_pupil = None
        self.closed_eye_frames = 0
        self.current_wheel_angle = -math.pi / 2
        self.is_closed_eye = False

        # 先初始化 UI
        self.init_ui()
        
        # 创建定时器（但先不启动）
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        # 延迟启动摄像头
        QTimer.singleShot(500, self.initialize_camera)

    def initialize_camera(self):
        """延迟初始化摄像头"""
        print(f"[EyeTracker] 正在打开摄像头 {Config.EYE_CAMERA_INDEX}...")
        self.info_label.setText(f"正在打开摄像头 {Config.EYE_CAMERA_INDEX}...")
        self.info_label.setStyleSheet("color: #ffcc00;")
        
        # 强制刷新UI
        QApplication.processEvents()
        
        self.cap = cv2.VideoCapture(Config.EYE_CAMERA_INDEX)
        
        if self.cap is None:
            print(f"[EyeTracker] cv2.VideoCapture 返回 None！")
            self.info_label.setText(f"【错误】摄像头初始化失败！")
            self.info_label.setStyleSheet("color: #ff4444;")
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.EYE_CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.EYE_CAMERA_HEIGHT)
        
        # 等待摄像头稳定
        time.sleep(0.5)
        
        if self.cap.isOpened():
            # 尝试读取一帧来确认摄像头真正可用
            ret, test_frame = self.cap.read()
            if ret and test_frame is not None:
                print(f"[EyeTracker] 摄像头 {Config.EYE_CAMERA_INDEX} 打开成功！帧尺寸: {test_frame.shape}")
                self.camera_initialized = True
                self.info_label.setText("摄像头已连接，开始追踪...")
                self.info_label.setStyleSheet("color: #00ff00;")
                
                # 启动主循环定时器
                self.timer.start(33)  # 约30fps
            else:
                print(f"[EyeTracker] 摄像头打开但无法读取帧！")
                self.info_label.setText(f"【错误】摄像头已打开但无法读取画面！")
                self.info_label.setStyleSheet("color: #ff4444;")
                self.camera_initialized = False
        else:
            print(f"[EyeTracker] 摄像头 {Config.EYE_CAMERA_INDEX} 打开失败！")
            self.info_label.setText(f"【错误】摄像头 {Config.EYE_CAMERA_INDEX} 打开失败！")
            self.info_label.setStyleSheet("color: #ff4444;")
            self.camera_initialized = False

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # 原始画面标签
        layout.addWidget(QLabel("原始画面 (绿圈为拟合结果, 黄十为基准):"))
        self.video_label = QLabel()
        self.video_label.setFixedSize(320, 240)
        self.video_label.setStyleSheet("border: 2px solid #00e5f5; background-color: #14141e;")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.video_label)

        # 二值化掩码标签
        layout.addWidget(QLabel("二值化掩码 (必须是一个完整的白圆):"))
        self.thresh_label = QLabel()
        self.thresh_label.setFixedSize(320, 240)
        self.thresh_label.setStyleSheet("border: 2px solid #555; background-color: #14141e;")
        self.thresh_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.thresh_label)

        # 滑块1：闭眼阈值
        slider_layout1 = QHBoxLayout()
        slider_layout1.addWidget(QLabel("闭眼判定亮度:"))
        self.slider_blink = QSlider(Qt.Orientation.Horizontal)
        self.slider_blink.setRange(10, 150)
        self.slider_blink.setValue(self.blink_threshold)
        self.slider_blink.valueChanged.connect(lambda v: setattr(self, 'blink_threshold', v))
        slider_layout1.addWidget(self.slider_blink)
        layout.addLayout(slider_layout1)

        # 滑块2：二值化容差
        slider_layout2 = QHBoxLayout()
        slider_layout2.addWidget(QLabel("瞳孔提取容差:"))
        self.slider_bin = QSlider(Qt.Orientation.Horizontal)
        self.slider_bin.setRange(5, 80)
        self.slider_bin.setValue(self.bin_tolerance)
        self.slider_bin.valueChanged.connect(lambda v: setattr(self, 'bin_tolerance', v))
        slider_layout2.addWidget(self.slider_bin)
        layout.addLayout(slider_layout2)

        # 滑块3：长闭眼重置时间
        slider_layout3 = QHBoxLayout()
        slider_layout3.addWidget(QLabel("长闭眼重置帧数:"))
        self.slider_long_blink = QSlider(Qt.Orientation.Horizontal)
        self.slider_long_blink.setRange(5, 60)
        self.slider_long_blink.setValue(self.long_blink_frames)
        self.slider_long_blink.valueChanged.connect(lambda v: setattr(self, 'long_blink_frames', v))
        slider_layout3.addWidget(self.slider_long_blink)
        layout.addLayout(slider_layout3)

        # 状态信息标签
        self.info_label = QLabel("正在等待摄像头初始化...")
        self.info_label.setFont(QFont("Microsoft YaHei", 10))
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("color: #ffcc00;")
        layout.addWidget(self.info_label)
        
        # 调试信息标签
        self.debug_label = QLabel("帧计数: 0")
        self.debug_label.setStyleSheet("color: #888888; font-size: 9px;")
        layout.addWidget(self.debug_label)

    def detect_pupil_robust_ellipse(self, frame):
        """检测瞳孔位置"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(blurred)
        
        if min_val > self.blink_threshold:
            return None, None, np.zeros_like(gray), True

        _, thresh = cv2.threshold(gray, min_val + self.bin_tolerance, 255, cv2.THRESH_BINARY_INV)
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        pupil_center = None
        best_ellipse = None
        
        if contours:
            valid_contours = []
            for c in contours:
                area = cv2.contourArea(c)
                if 100 < area < 30000:
                    x, y, w, h = cv2.boundingRect(c)
                    aspect_ratio = float(w) / h if h > 0 else 0
                    if 0.5 < aspect_ratio < 2.0:
                        valid_contours.append(c)

            if valid_contours:
                largest_contour = max(valid_contours, key=cv2.contourArea)
                if len(largest_contour) >= 5:
                    best_ellipse = cv2.fitEllipse(largest_contour)
                    pupil_center = best_ellipse[0]
                    
        is_blink = (pupil_center is None)
        return pupil_center, best_ellipse, thresh, is_blink

    def update_frame(self):
        """主循环：读取帧并处理"""
        # 检查摄像头状态
        if not self.camera_initialized:
            return
            
        if self.cap is None:
            self.info_label.setText("【错误】摄像头对象为空！")
            self.info_label.setStyleSheet("color: #ff4444;")
            return
            
        if not self.cap.isOpened():
            self.info_label.setText("【错误】摄像头已断开！")
            self.info_label.setStyleSheet("color: #ff4444;")
            return

        # 读取帧
        ret, frame = self.cap.read()
        
        if not ret or frame is None:
            self.info_label.setText("【警告】无法读取画面，重试中...")
            self.info_label.setStyleSheet("color: #ffaa00;")
            return
        
        # 更新帧计数
        self.frame_count += 1
        self.debug_label.setText(f"帧计数: {self.frame_count} | 尺寸: {frame.shape[1]}x{frame.shape[0]}")
            
        # 水平翻转
        frame = cv2.flip(frame, 1)

        # 检测瞳孔
        raw_pupil_center, best_ellipse, thresh_img, is_blink = self.detect_pupil_robust_ellipse(frame)

        if is_blink:
            self.is_closed_eye = True
            self.closed_eye_frames += 1
            self.smoothed_pupil = None
            
            if self.closed_eye_frames > self.long_blink_frames:
                self.pupil_center_ref = None
                self.info_label.setText("【状态】长时间闭眼，基准已重置！")
                self.info_label.setStyleSheet("color: #ff4444;")
            else:
                self.info_label.setText(f"【状态】短时眨眼... ({self.closed_eye_frames}/{self.long_blink_frames})")
                self.info_label.setStyleSheet("color: #ffaa00;")
        else:
            self.is_closed_eye = False
            self.closed_eye_frames = 0
            
            if self.smoothed_pupil is None:
                self.smoothed_pupil = raw_pupil_center
            else:
                sx = self.ema_alpha * raw_pupil_center[0] + (1 - self.ema_alpha) * self.smoothed_pupil[0]
                sy = self.ema_alpha * raw_pupil_center[1] + (1 - self.ema_alpha) * self.smoothed_pupil[1]
                self.smoothed_pupil = (sx, sy)
            
            if best_ellipse is not None:
                cv2.ellipse(frame, best_ellipse, (0, 255, 0), 2)
            
            if self.pupil_center_ref is None:
                self.pupil_center_ref = self.smoothed_pupil
                self.info_label.setText("【状态】基准已锁定！")
                self.info_label.setStyleSheet("color: #00ff00;")
            else:
                self.info_label.setText("【状态】追踪中...")
                self.info_label.setStyleSheet("color: #00ff00;")
                dx = self.smoothed_pupil[0] - self.pupil_center_ref[0]
                
                if abs(dx) > self.instant_reset_thresh:
                    self.pupil_center_ref = self.smoothed_pupil
                    dx = 0
                
                self.process_tracking(dx)

        # 绘制基准点
        if self.pupil_center_ref is not None:
            rx, ry = int(self.pupil_center_ref[0]), int(self.pupil_center_ref[1])
            cv2.drawMarker(frame, (rx, ry), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
            
        # 绘制当前瞳孔位置
        if self.smoothed_pupil is not None and not self.is_closed_eye:
            px, py = int(self.smoothed_pupil[0]), int(self.smoothed_pupil[1])
            cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

        # 显示画面
        self.display_frame(frame, thresh_img)

    def display_frame(self, frame, thresh_img):
        """将 OpenCV 图像显示到 Qt Label"""
        try:
            # 缩放到显示尺寸
            display_frame = cv2.resize(frame, (320, 240))
            display_thresh = cv2.resize(thresh_img, (320, 240))

            # 转换颜色空间并显示原始画面
            rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            q_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            self.video_label.setPixmap(QPixmap.fromImage(q_img))

            # 显示二值化掩码
            thresh_rgb = cv2.cvtColor(display_thresh, cv2.COLOR_GRAY2RGB)
            h2, w2, ch2 = thresh_rgb.shape
            bytes_per_line2 = ch2 * w2
            q_img2 = QImage(thresh_rgb.data, w2, h2, bytes_per_line2, QImage.Format.Format_RGB888)
            self.thresh_label.setPixmap(QPixmap.fromImage(q_img2))
            
        except Exception as e:
            print(f"[EyeTracker] 显示帧时出错: {e}")

    def process_tracking(self, dx):
        """处理眼动追踪，更新轮盘角度"""
        if abs(dx) > self.deadzone_x:
            speed_ratio = min((abs(dx) - self.deadzone_x) / self.max_pupil_offset, 1.0)
            rotation_speed = 0.02 + 0.08 * speed_ratio
            if dx < 0:
                self.current_wheel_angle -= rotation_speed
            else:
                self.current_wheel_angle += rotation_speed
            self.current_wheel_angle %= (2 * math.pi)

        # 将计算出的角度放入队列
        if self.q_gaze:
            try:
                if self.q_gaze.full():
                    self.q_gaze.get_nowait()
                self.q_gaze.put_nowait(self.current_wheel_angle)
            except Exception:
                pass

    def closeEvent(self, event):
        """关闭窗口时释放资源"""
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            print("[EyeTracker] 摄像头已释放")
        super().closeEvent(event)


# 独立进程的入口函数
def eye_process_main(q_gaze, stop_event, camera_ready_event=None):
    """
    眼动追踪进程入口
    
    Args:
        q_gaze: 用于发送视线角度的队列
        stop_event: 停止信号
        camera_ready_event: 等待主摄像头初始化完成的事件（可选）
    """
    # 等待主摄像头初始化完成
    if camera_ready_event is not None:
        print("[EyeProc] 等待主摄像头初始化完成...")
        wait_result = camera_ready_event.wait(timeout=15.0)
        if wait_result:
            print("[EyeProc] 主摄像头已就绪，延迟启动眼动摄像头...")
        else:
            print("[EyeProc] 等待主摄像头超时，继续启动...")
        
        # 额外延迟，确保 USB 带宽稳定
        time.sleep(2.0)
    else:
        # 如果没有事件，使用固定延迟
        delay = getattr(Config, 'EYE_CAMERA_STARTUP_DELAY', 3.0)
        print(f"[EyeProc] 等待 {delay} 秒后启动...")
        time.sleep(delay)
    
    print("[EyeProc] 启动眼动追踪窗口...")
    
    app = QApplication(sys.argv)
    window = EyeTrackerWindow(q_gaze=q_gaze)
    window.show()
    
    # 定时检查是否需要退出进程
    def check_stop():
        if stop_event.is_set():
            print("[EyeProc] 收到停止信号，正在退出...")
            window.close()
            app.quit()
            
    timer = QTimer()
    timer.timeout.connect(check_stop)
    timer.start(500)
    
    sys.exit(app.exec())