import sys
import cv2
import numpy as np
import math
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, 
                               QVBoxLayout, QHBoxLayout, QSlider)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont

# 导入你的眼动轮盘组件 (确保 eye_wheel.py 在同级目录)
from eye_wheel import EyeWheel

class EyeTrackerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("高精度微动眼动追踪 - 长闭眼重置版")
        self.resize(1100, 750)
        self.setStyleSheet("background-color: #080c18; color: white;")

        self.cap = cv2.VideoCapture(22) # 你的摄像头ID
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # === 核心参数 ===
        self.blink_threshold = 10     # 闭眼判定（最暗点亮度大于此值算闭眼）
        self.bin_tolerance = 10       # 二值化容差（比最暗点亮多少的区域算瞳孔）
        
        self.pupil_center_ref = None  # 基准点
        self.smoothed_pupil = None    # 当前平滑后的瞳孔点
        self.ema_alpha = 0.4          # 平滑系数 (稍微调高，降低延迟)
        
        # --- 新增：闭眼计时相关参数 ---
        self.closed_eye_frames = 0    # 当前连续闭眼的帧数
        self.long_blink_frames = 20   # 连续闭眼多少帧算作“长闭眼”并重置基准 (20帧 * 30ms = 600ms)
        
        self.wheel_center_x = 320     
        self.wheel_center_y = 320     
        self.R_in = 60                
        self.R_out = 190              
        
        self.deadzone_x = 3.0         
        self.max_pupil_offset = 15.0  
        self.instant_reset_thresh = 300.0 # 瞬间重置阈值
        
        self.current_wheel_angle = -math.pi / 2
        self.is_closed_eye = False

        self.init_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # ================= 左侧：视频与控制 =================
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.video_label = QLabel()
        self.video_label.setFixedSize(320, 240)
        self.video_label.setStyleSheet("border: 2px solid #00e5f5; background-color: #14141e;")
        left_layout.addWidget(QLabel("原始画面 (绿圈为拟合结果, 黄十为基准):"))
        left_layout.addWidget(self.video_label)

        self.thresh_label = QLabel()
        self.thresh_label.setFixedSize(320, 240)
        self.thresh_label.setStyleSheet("border: 2px solid #555; background-color: #14141e;")
        left_layout.addWidget(QLabel("二值化掩码 (必须是一个完整的白圆):"))
        left_layout.addWidget(self.thresh_label)

        # 滑块1：闭眼阈值
        slider_layout1 = QHBoxLayout()
        slider_layout1.addWidget(QLabel("闭眼判定亮度:"))
        self.slider_blink = QSlider(Qt.Orientation.Horizontal)
        self.slider_blink.setRange(10, 150)
        self.slider_blink.setValue(self.blink_threshold)
        self.slider_blink.valueChanged.connect(lambda v: setattr(self, 'blink_threshold', v))
        slider_layout1.addWidget(self.slider_blink)
        left_layout.addLayout(slider_layout1)

        # 滑块2：二值化容差
        slider_layout2 = QHBoxLayout()
        slider_layout2.addWidget(QLabel("瞳孔提取容差:"))
        self.slider_bin = QSlider(Qt.Orientation.Horizontal)
        self.slider_bin.setRange(5, 80)
        self.slider_bin.setValue(self.bin_tolerance)
        self.slider_bin.valueChanged.connect(lambda v: setattr(self, 'bin_tolerance', v))
        slider_layout2.addWidget(self.slider_bin)
        left_layout.addLayout(slider_layout2)

        # 滑块3：长闭眼重置时间 (新增)
        slider_layout3 = QHBoxLayout()
        slider_layout3.addWidget(QLabel("长闭眼重置帧数:"))
        self.slider_long_blink = QSlider(Qt.Orientation.Horizontal)
        self.slider_long_blink.setRange(5, 60) # 150ms 到 1800ms
        self.slider_long_blink.setValue(self.long_blink_frames)
        self.slider_long_blink.valueChanged.connect(lambda v: setattr(self, 'long_blink_frames', v))
        slider_layout3.addWidget(self.slider_long_blink)
        left_layout.addLayout(slider_layout3)

        self.info_label = QLabel("系统准备就绪。")
        self.info_label.setFont(QFont("Microsoft YaHei", 10))
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("color: #ffcc00;")
        left_layout.addWidget(self.info_label)

        main_layout.addWidget(left_panel, 1)

        # ================= 右侧：眼动轮盘 =================
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.eye_wheel = EyeWheel()
        right_layout.addWidget(self.eye_wheel)
        main_layout.addWidget(right_panel, 1)

    def detect_pupil_robust_ellipse(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # 稍微模糊去噪
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(blurred)
        
        if min_val > self.blink_threshold:
            return None, None, np.zeros_like(gray), True

        # 1. 自适应二值化提取黑色的瞳孔
        _, thresh = cv2.threshold(gray, min_val + self.bin_tolerance, 255, cv2.THRESH_BINARY_INV)
        
        # 2. 形态学闭运算：填补瞳孔中间的反光点（高光造成的黑洞）
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
        
        # 3. 形态学开运算：去除周围细小的噪点和睫毛
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        pupil_center = None
        best_ellipse = None
        
        if contours:
            valid_contours = []
            for c in contours:
                area = cv2.contourArea(c)
                # 面积过滤
                if 100 < area < 30000:
                    # 长宽比过滤：剔除狭长的阴影/睫毛
                    x, y, w, h = cv2.boundingRect(c)
                    aspect_ratio = float(w) / h
                    if 0.5 < aspect_ratio < 2.0:
                        valid_contours.append(c)

            if valid_contours:
                # 在符合形状的轮廓中找最大的
                largest_contour = max(valid_contours, key=cv2.contourArea)
                if len(largest_contour) >= 5:
                    best_ellipse = cv2.fitEllipse(largest_contour)
                    pupil_center = best_ellipse[0] # (cx, cy)
                    
        is_blink = (pupil_center is None)
        return pupil_center, best_ellipse, thresh, is_blink

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret: return
        frame = cv2.flip(frame, 1)

        raw_pupil_center, best_ellipse, thresh_img, is_blink = self.detect_pupil_robust_ellipse(frame)

        if is_blink:
            self.is_closed_eye = True
            self.closed_eye_frames += 1
            self.smoothed_pupil = None # 闭眼时当前红点消失
            
            # 判断是否达到长闭眼阈值
            if self.closed_eye_frames > self.long_blink_frames:
                self.pupil_center_ref = None # 只有长闭眼才重置基准
                self.info_label.setText("【状态】长时间闭眼，基准已重置！")
                self.info_label.setStyleSheet("color: #ff4444;")
            else:
                self.info_label.setText(f"【状态】短时眨眼... ({self.closed_eye_frames}/{self.long_blink_frames})")
                self.info_label.setStyleSheet("color: #ffaa00;")
        else:
            self.is_closed_eye = False
            self.closed_eye_frames = 0 # 睁眼后计数器清零
            
            # EMA 平滑
            if self.smoothed_pupil is None:
                self.smoothed_pupil = raw_pupil_center
            else:
                sx = self.ema_alpha * raw_pupil_center[0] + (1 - self.ema_alpha) * self.smoothed_pupil[0]
                sy = self.ema_alpha * raw_pupil_center[1] + (1 - self.ema_alpha) * self.smoothed_pupil[1]
                self.smoothed_pupil = (sx, sy)
            
            # 绘制绿色椭圆，让你看到它到底拟合了什么
            if best_ellipse is not None:
                cv2.ellipse(frame, best_ellipse, (0, 255, 0), 2)
            
            # 基准点死锁与更新逻辑
            if self.pupil_center_ref is None:
                self.pupil_center_ref = self.smoothed_pupil
                self.info_label.setText("【状态】基准已死锁！")
                self.info_label.setStyleSheet("color: #00ff00;")
            else:
                self.info_label.setText("【状态】追踪中...")
                self.info_label.setStyleSheet("color: #00ff00;")
                dx = self.smoothed_pupil[0] - self.pupil_center_ref[0]
                
                # 瞬间重置（如果眼球突然发生超大位移，比如摄像头动了）
                if abs(dx) > self.instant_reset_thresh:
                    self.pupil_center_ref = self.smoothed_pupil
                    dx = 0
                
                self.process_tracking(dx)

        # 绘制基准十字线 (黄色) - 即使短时闭眼，只要基准没丢，就继续画出来
        if self.pupil_center_ref is not None:
            rx, ry = int(self.pupil_center_ref[0]), int(self.pupil_center_ref[1])
            cv2.drawMarker(frame, (rx, ry), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
            
        # 绘制当前红点
        if self.smoothed_pupil is not None and not self.is_closed_eye:
            px, py = int(self.smoothed_pupil[0]), int(self.smoothed_pupil[1])
            cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

        # 显示画面
        display_frame = cv2.resize(frame, (320, 240))
        display_thresh = cv2.resize(thresh_img, (320, 240))

        thresh_rgb = cv2.cvtColor(display_thresh, cv2.COLOR_GRAY2RGB)
        self.thresh_label.setPixmap(QPixmap.fromImage(QImage(thresh_rgb.data, 320, 240, 320*3, QImage.Format.Format_RGB888)))
        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        self.video_label.setPixmap(QPixmap.fromImage(QImage(rgb_frame.data, 320, 240, 320*3, QImage.Format.Format_RGB888)))

    def process_tracking(self, dx):
        if abs(dx) > self.deadzone_x:
            speed_ratio = min((abs(dx) - self.deadzone_x) / self.max_pupil_offset, 1.0)
            rotation_speed = 0.02 + 0.08 * speed_ratio
            if dx < 0: self.current_wheel_angle -= rotation_speed
            else: self.current_wheel_angle += rotation_speed
            self.current_wheel_angle %= (2 * math.pi)

        target_r = (self.R_in + self.R_out) / 2
        cx = self.wheel_center_x + target_r * math.cos(self.current_wheel_angle)
        cy = self.wheel_center_y + target_r * math.sin(self.current_wheel_angle)
        self.eye_wheel.set_gaze(cx, cy, visible=True)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = EyeTrackerWindow()
    window.show()
    sys.exit(app.exec())