# -*- coding: utf-8 -*-
"""
全局配置文件
"""

class Config:
    CAMERA_INDEX = 21
    CAMERA_WIDTH = 640
    CAMERA_HEIGHT = 480
    
    EYE_CAMERA_INDEX = 22     
    EYE_CAMERA_WIDTH = 640
    EYE_CAMERA_HEIGHT = 480
    
    # EMG 串口配置
    EMG_PORT = '/dev/ttyUSB0'
    EMG_BAUDRATE = 115200
    
    # EEG 串口配置
    EEG_PORT = '/dev/ttyACM0'
    EEG_BAUDRATE = 115200
    
    # LLM 配置
    LLM_HOST = "http://localhost:11434"
    LLM_MODEL = "qwen2.5:0.5b"
    
    # ==========================================
    # 交互控制模式与触发参数
    # ==========================================
    ENABLE_EMG_CONTROL = False   # 是否启用肌电控制 (True/False)
    ENABLE_EEG_CONTROL = False   # 是否启用脑电控制 (True/False)
    TRIGGER_THRESHOLD = 0.8     # 随机森林模型输出概率大于此值时认为触发成功
    TRIGGER_COOLDOWN = 1.0      # 两次触发之间的冷却时间限制 (秒)
    
    # ==========================================
    # 眼动追踪与轮盘控制参数
    # ==========================================
    BLINK_THRESHOLD = 10        # 闭眼判定（最暗点亮度大于此值算闭眼）
    BIN_TOLERANCE = 10          # 二值化容差（比最暗点亮多少的区域算瞳孔）
    LONG_BLINK_FRAMES = 20      # 连续闭眼多少帧算作"长闭眼"并重置基准
    EMA_ALPHA = 0.4             # 平滑系数 (降低抖动)
    DEADZONE_X = 3.0            # X轴死区 (低于此偏移量不移动轮盘)
    MAX_PUPIL_OFFSET = 15.0     # 最大瞳孔偏移量 (用于计算旋转速度)
    INSTANT_RESET_THRESH = 300.0# 瞬间重置阈值 (防摄像头剧烈晃动)
    
    # ==========================================
    # 摄像头启动延迟（秒）
    # ==========================================
    EYE_CAMERA_STARTUP_DELAY = 3.0  # 眼动摄像头启动前等待时间

    # ==========================================
    # 眼动摄像头设备（所有方案共用）
    # ==========================================
    # 注意：/dev/video20 由眼动控制器独占，CameraProc 不再启动，避免抢占设备。
    PCR_DEVICE = "/dev/video20"
    PCR_WIDTH = 640
    PCR_HEIGHT = 480
    PCR_MIRROR = False
    PCR_FPS = 120

    # P-CR 标定文件（方案一专用）
    PCR_WHEEL_CALIBRATION_FILE = "eye/pcr_wheel_calibration.npz"
    PCR_LEGACY_CALIBRATION_FILE = "eye/pcr_calibration.npz"
    PCR_CALIBRATION_SAMPLES = 24

    # ==========================================
    # 眼动追踪方案选择
    # ==========================================
    #   "scheme1"  = P-CR 方案一：17 点标定 + EMG/EEG 确认（原有方案）
    #   "scheme2"  = P-CR 方案二：4 点标定方向控制 + 眼动确认
    #   "nn_gaze"  = 方案三：YuNet + L2CS-Net ONNX 神经网络注视估计
    #                8 点多项式校准 → 扇区吸附
    #                K1 实测: FaceDet ~20ms / GazeNet ~500ms / UI 30fps 流畅
    PCR_SCHEME = "nn_gaze"

    # ----- 方案二专用参数 -----
    PCR_SCHEME2_CALIBRATION_FILE = "eye/pcr_scheme2_calibration.npz"
    PCR_SCHEME2_SAMPLES = 12
    PCR_S2_LEFT_EXTRA  = 120
    PCR_S2_RIGHT_EXTRA = 120
    PCR_S2_TOP_Y       = 0
    PCR_S2_CENTER_MARGIN = 2.0
    PCR_S2_ROTATE_SPEED = 1.2
    PCR_S2_CONFIRM_HOLD = 4.0
    PCR_S2_CONFIRM_COOLDOWN = 1.5

    # ==========================================
    # NN Gaze 方案三专用参数
    # ==========================================
    # 模型选择：
    #   "fast"     → mobileone_s0_gaze.onnx（5MB，推理更快，精度略低）
    #   "accurate" → resnet34_gaze.onnx（82MB，精度更高，推理较慢）
    NN_GAZE_MODEL = "fast"

    # 推理输入分辨率（默认 448 = 模型原始尺寸，无需修改 ONNX graph）
    # 改为 224 可获得约 4× 推理加速，但需要 pip install onnx
    NN_GAZE_INPUT_SIZE = 448

    # 校准文件（与 P-CR 分开存放，互不覆盖）
    NN_GAZE_CALIBRATION_FILE = "eye/nn_gaze_calibration.npz"

    # 每个校准点的采样帧数（UI tick 30fps 填充，按空格确认时取 median）
    # 12 帧 ≈ 保持稳定 0.4 秒即可按空格确认
    NN_GAZE_SAMPLES_PER_POINT = 12

    # 是否镜像翻转摄像头画面（摄像头正对用户时通常需要翻转）
    NN_GAZE_MIRROR = True

    # 队列尺寸配置
    Q_FRAME = 4
    Q_COORD = 8
    Q_EMG_RAW = 16
    Q_EMG_RMS = 8
    Q_EMG_FFT = 4
    Q_EMG_RES = 4
    Q_EEG_RAW = 16
    Q_EEG_PWR = 4
    Q_EEG_ATT = 8
    Q_EEG_MED = 8
    Q_EEG_RES = 4
    Q_COORD_TO_EMG = 8
    Q_LLM_REQ = 4
    Q_LLM_RES = 4