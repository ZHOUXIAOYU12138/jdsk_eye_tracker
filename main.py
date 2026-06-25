#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模态拼音眼动输入系统（P-CR 集成版）

变化：
1. 不再启动 eye_tracker_window / 旧 EyeProc；
2. /dev/video20 由 PCRUIController 独占，CameraPanel 显示眼动调试画面；
3. P-CR 映射坐标直接驱动 EyeWheel；
4. C 键启动 8 点“轮盘分区外围”校准，空格采样，X 取消。
"""

import sys
import time
import math
import multiprocessing as mp
import threading
import termios
import tty
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QTimer, QObject, Signal
from PySide6.QtGui import QFont

from config import Config
from process_emg import emg_process_main
from process_eeg import eeg_process_main
from process_llm import llm_process_main
from main_window import MainWindow
from pcr_ui_controller import PCRUIController
from pcr_scheme2_controller import PCRScheme2Controller
from eye_stream_window import EyeStreamWindow

QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseOpenGLES)


def drain_queue(q):
    items = []
    while not q.empty():
        try:
            items.append(q.get_nowait())
        except Exception:
            break
    return items


def put_latest(q, item):
    try:
        if q.full():
            q.get_nowait()
        q.put_nowait(item)
    except Exception:
        pass


def main():
    mp.set_start_method("spawn", force=True)

    q_emg_raw = mp.Queue(Config.Q_EMG_RAW)
    q_emg_rms = mp.Queue(Config.Q_EMG_RMS)
    q_emg_fft = mp.Queue(Config.Q_EMG_FFT)
    q_emg_result = mp.Queue(Config.Q_EMG_RES)
    q_coord_to_emg = mp.Queue(Config.Q_COORD_TO_EMG)

    q_eeg_raw = mp.Queue(Config.Q_EEG_RAW)
    q_eeg_power = mp.Queue(Config.Q_EEG_PWR)
    q_eeg_attention = mp.Queue(Config.Q_EEG_ATT)
    q_eeg_meditation = mp.Queue(Config.Q_EEG_MED)
    q_eeg_result = mp.Queue(Config.Q_EEG_RES)

    q_llm_req = mp.Queue(Config.Q_LLM_REQ)
    q_llm_res = mp.Queue(Config.Q_LLM_RES)
    stop_event = mp.Event()

    # 注意：不再启动 CameraProc 或旧 EyeProc。
    # /dev/video20 被 P-CR UI 控制器独占，避免两个进程同时占用同一个 V4L2 设备。
    emg_proc = mp.Process(
        target=emg_process_main,
        args=(q_emg_raw, q_emg_rms, q_emg_fft, q_emg_result, q_coord_to_emg, stop_event),
        kwargs=dict(port=Config.EMG_PORT, baudrate=Config.EMG_BAUDRATE),
        name="EMGProc", daemon=True,
    )
    eeg_proc = mp.Process(
        target=eeg_process_main,
        args=(q_eeg_raw, q_eeg_power, q_eeg_attention, q_eeg_meditation, q_eeg_result, stop_event),
        kwargs=dict(port=Config.EEG_PORT, baudrate=Config.EEG_BAUDRATE),
        name="EEGProc", daemon=True,
    )
    llm_proc = mp.Process(
        target=llm_process_main,
        args=(q_llm_req, q_llm_res, stop_event),
        kwargs=dict(host=Config.LLM_HOST, model_name=Config.LLM_MODEL),
        name="LLMProc", daemon=True,
    )

    print("[Main] 启动 EMG / EEG / LLM 子进程；P-CR 将在主 UI 内启动。")
    for proc in (emg_proc, eeg_proc, llm_proc):
        proc.start()
        print(f"  {proc.name:<12} PID={proc.pid}")

    app = QApplication(sys.argv)
    font = QFont("Microsoft YaHei", 10)
    font.setBold(True)
    app.setFont(font)
    app.setStyle("Fusion")

    window = MainWindow(q_llm_req)
    window.show()
    window.raise_()
    window.activateWindow()
    window.set_ws_status(True)

    # 眼动视频流细条窗口（屏幕最左侧，不抢焦点）
    eye_win = EyeStreamWindow()
    eye_win.show()

    def on_pcr_gaze(x, y):
        put_latest(q_coord_to_emg, (round(x, 1), round(y, 1)))

    scheme = getattr(Config, "PCR_SCHEME", "scheme1")
    if scheme == "scheme2":
        print("[Main] P-CR 方案二：4 点方向控制 + 眼动确认")
        pcr = PCRScheme2Controller(
            window=window,
            eye_window=eye_win,
            device=Config.PCR_DEVICE,
            width=Config.PCR_WIDTH,
            height=Config.PCR_HEIGHT,
            mirror=Config.PCR_MIRROR,
            calibration_path=Config.PCR_SCHEME2_CALIBRATION_FILE,
            samples_per_point=Config.PCR_SCHEME2_SAMPLES,
            left_extra=Config.PCR_S2_LEFT_EXTRA,
            right_extra=Config.PCR_S2_RIGHT_EXTRA,
            top_y=Config.PCR_S2_TOP_Y,
            center_margin=Config.PCR_S2_CENTER_MARGIN,
            rotate_speed=Config.PCR_S2_ROTATE_SPEED,
            confirm_hold=Config.PCR_S2_CONFIRM_HOLD,
            confirm_cooldown=Config.PCR_S2_CONFIRM_COOLDOWN,
            gaze_callback=on_pcr_gaze,
        )
    else:
        print("[Main] P-CR 方案一：17 点标定 + EMG/EEG 确认")
        pcr = PCRUIController(
            window=window,
            eye_window=eye_win,
            device=Config.PCR_DEVICE,
            width=Config.PCR_WIDTH,
            height=Config.PCR_HEIGHT,
            mirror=Config.PCR_MIRROR,
            calibration_path=Config.PCR_WHEEL_CALIBRATION_FILE,
            legacy_calibration_path=Config.PCR_LEGACY_CALIBRATION_FILE,
            samples_per_point=Config.PCR_CALIBRATION_SAMPLES,
            gaze_callback=on_pcr_gaze,
        )
    window.set_pcr_controller(pcr)
    pcr.start()

    # ------------------------------------------------------------------ #
    #  终端模拟触发：在终端按 Enter / T 键即模拟一次 trigger_click()       #
    #  使用 Qt 信号槽（跨线程 QueuedConnection），无需 invokeMethod。      #
    #  - Enter / T  -> 进入当前焦点的子轮盘（与 EMG/EEG 触发等价）        #
    #  - Q          -> 优雅退出程序                                        #
    # ------------------------------------------------------------------ #

    # 桥接对象：在子线程发射信号 -> Qt 自动在主线程调用槽
    class _TriggerBridge(QObject):
        do_trigger = Signal()      # 触发轮盘点击
        do_quit    = Signal()      # 退出程序

    _bridge = _TriggerBridge()
    _bridge.do_trigger.connect(window.trigger_click)          # 主线程槽
    _bridge.do_quit.connect(QApplication.instance().quit)     # 主线程槽

    def _terminal_trigger_loop(bridge, stop_ev):
        import select as _sel
        fd = sys.stdin.fileno()
        old_attrs = termios.tcgetattr(fd)
        print("[SimTrigger] 已启动 -> 按 Enter/T 模拟触发，Q 退出")
        try:
            tty.setraw(fd)
            while not stop_ev.is_set():
                r, _, _ = _sel.select([sys.stdin], [], [], 0.1)
                if not r:
                    continue
                ch = sys.stdin.read(1)
                if ch in ("\r", "\n", "t", "T"):
                    bridge.do_trigger.emit()   # 信号跨线程，Qt 自动切换到主线程
                    focus = window.focus_text.text() if hasattr(window, "focus_text") else "?"
                    print(f"\r[SimTrigger] 触发 -> 焦点: {focus}          ", flush=True)
                elif ch in ("q", "Q"):
                    print("\r[SimTrigger] 收到 Q，退出...", flush=True)
                    stop_ev.set()
                    bridge.do_quit.emit()
                    break
        except Exception as exc:
            print(f"\r[SimTrigger] 异常: {exc}", flush=True)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
            print("\r[SimTrigger] 终端已恢复正常模式")

    trigger_thread = threading.Thread(
        target=_terminal_trigger_loop,
        args=(_bridge, stop_event),
        name="SimTrigger",
        daemon=True,
    )
    trigger_thread.start()


    t_val = [0.0]
    def update_vitals():
        t_val[0] += 0.1
        window.set_vitals(
            hr=int(72 + math.sin(t_val[0]) * 5),
            spo2=98,
            temp=36.6,
            delay=int(10 + (t_val[0] * 7) % 5),
        )

    vitals_timer = QTimer()
    vitals_timer.setTimerType(Qt.TimerType.CoarseTimer)   # 500ms 不需要高精度
    vitals_timer.timeout.connect(update_vitals)
    vitals_timer.start(500)

    # 方案二同时支持眼动确认（看顶部保持）和 EMG/EEG 触发，两者均可激活
    last_trigger_time = 0.0
    def poll_queues():
        nonlocal last_trigger_time

        for batch in drain_queue(q_emg_raw):
            window.push_emg_raw(batch)
        for value in drain_queue(q_emg_rms):
            window.push_emg_rms(value)

        emg_ffts = drain_queue(q_emg_fft)
        if emg_ffts:
            window.set_emg_fft(emg_ffts[-1])

        emg_triggered = False
        if Config.ENABLE_EMG_CONTROL:
            for label, prob in drain_queue(q_emg_result):
                if label == 1 and prob > Config.TRIGGER_THRESHOLD:
                    emg_triggered = True
                    break

        for batch in drain_queue(q_eeg_raw):
            window.eeg_panel.push_raw_samples(batch)
        eeg_powers = drain_queue(q_eeg_power)
        if eeg_powers:
            window.eeg_panel.set_power_bands(eeg_powers[-1])
        eeg_attentions = drain_queue(q_eeg_attention)
        if eeg_attentions:
            window.eeg_panel.set_attention(eeg_attentions[-1])
        eeg_meditations = drain_queue(q_eeg_meditation)
        if eeg_meditations:
            window.eeg_panel.set_meditation(eeg_meditations[-1])

        eeg_triggered = False
        if Config.ENABLE_EEG_CONTROL:
            for label, prob in drain_queue(q_eeg_result):
                if label == 1 and prob > Config.TRIGGER_THRESHOLD:
                    eeg_triggered = True
                    break

        now = time.time()
        if (emg_triggered or eeg_triggered) and now - last_trigger_time >= Config.TRIGGER_COOLDOWN:
            window.trigger_click()
            last_trigger_time = now

        responses = drain_queue(q_llm_res)
        if responses:
            window._on_ai_response(responses[-1])

    poll_timer = QTimer()
    poll_timer.setTimerType(Qt.TimerType.PreciseTimer)    # 60fps 精确计时
    poll_timer.timeout.connect(poll_queues)
    poll_timer.start(16)   # ~62.5fps（原 50ms/20fps）

    ret = app.exec()

    pcr.stop()
    stop_event.set()
    for proc in (emg_proc, eeg_proc, llm_proc):
        proc.join(timeout=3)
        if proc.is_alive():
            proc.terminate()
    return ret


if __name__ == "__main__":
    sys.exit(main())