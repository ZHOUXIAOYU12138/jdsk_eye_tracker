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
    ENABLE_EMG_CONTROL = True   # 是否启用肌电控制 (True/False)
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
    # P-CR 眼动追踪（集成到主 UI）
    # ==========================================
    # 注意：/dev/video20 由 P-CR UI 控制器独占，CameraProc 不再启动，避免抢占设备。
    PCR_DEVICE = "/dev/video21"
    PCR_WIDTH = 640
    PCR_HEIGHT = 480
    PCR_MIRROR = False
    PCR_FPS = 120

    # 新的“轮盘分区标定”文件。第一次会回退读取 eye/pcr_calibration.npz 中的 ROI。
    PCR_WHEEL_CALIBRATION_FILE = "eye/pcr_wheel_calibration.npz"
    PCR_LEGACY_CALIBRATION_FILE = "eye/pcr_calibration.npz"

    # 每一个轮盘分区校准点的有效 P-CR 帧数（30 FPS 下约 0.8 秒）
    PCR_CALIBRATION_SAMPLES = 24

    # ==========================================
    # P-CR 交互方案选择
    # ==========================================
    #   "scheme1" = 方案一：17 点标定，凝视位置直接吸附到轮盘扇区，
    #               由 EMG/EEG 触发确认（原有方案）。
    #   "scheme2" = 方案二：4 点标定的方向控制模式，
    #               看中间→暂停，看左→逆时针，看右→顺时针，
    #               看顶部保持一段时间→确认（默认开启眼动确认）。
    PCR_SCHEME = "scheme2"

    # ----- 方案二专用参数 -----
    # 方案二标定文件（与方案一分开存放，避免互相覆盖）
    PCR_SCHEME2_CALIBRATION_FILE = "eye/pcr_scheme2_calibration.npz"

    # 方案二每个方向标定点的采样帧数（手动按空格，每按一次记 1 帧）
    PCR_SCHEME2_SAMPLES = 12

    # 4 个标定点在 EyeWheel 局部坐标系（640×640）中的目标位置。
    #   中间：轮盘圆心
    #   左：  轮盘最左侧再向左 LEFT_EXTRA 像素
    #   右：  轮盘最右侧再向右 RIGHT_EXTRA 像素
    #   顶：  整个 UI 最顶部（用 y≈0 表示抬头看屏幕顶端）
    PCR_S2_LEFT_EXTRA  = 120     # 左点相对轮盘左缘再向左的距离（像素）
    PCR_S2_RIGHT_EXTRA = 120     # 右点相对轮盘右缘再向右的距离（像素）
    PCR_S2_TOP_Y       = 0       # 顶点的 y 坐标（EyeWheel 局部坐标，越小越靠上）

    # 方向判定：当前凝视向量与 4 个标定向量做最近邻分类。
    # 死区——分类为"中间"时，焦点完全不动（一个区间内都不动）。
    # 这里的"中间余量"指：当最近邻是中点，或与中点距离比次近邻接近到一定比例时，判为暂停。
    PCR_S2_CENTER_MARGIN = 1.25  # 次近距离 / 中点距离 < 此值时仍判为"中间"（越大死区越大）

    # 旋转速度：每秒转过的"扇区数"（EyeWheel 主菜单 8 扇区 → 每扇区 45°）。
    # 喂给 EyeWheel 的虚拟凝视坐标会以此角速度绕圆心旋转。
    PCR_S2_ROTATE_SPEED = 1.2    # 扇区/秒，越大转得越快

    # 确认：持续注视顶部点累计多少秒触发一次 trigger_click()。
    PCR_S2_CONFIRM_HOLD = 1.2    # 秒
    # 确认后冷却时间，防止连发。
    PCR_S2_CONFIRM_COOLDOWN = 1.5  # 秒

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