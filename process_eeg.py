# -*- coding: utf-8 -*-
"""
EEG子进程 - 独立进程运行 (m2cgen 极速纯净版)
负责：TGAM串口读取/解析 → 缓冲 → FFT预处理 → 纯Python极速推理 → 结果入队
"""

import time


def eeg_process_main(
    raw_wave_queue,    # 向UI发送原始波形样本批次 list[int]
    power_queue,       # 向UI发送8频段功率 dict
    attention_queue,   # 向UI发送专注度 int
    meditation_queue,  # 向UI发送放松度 int
    result_queue,      # 向主进程发送推理结果 (label:int, prob:float)
    stop_event,
    port='/dev/ttyACM0',
    baudrate=115200,
):
    """EEG子进程入口"""
    import serial
    import numpy as np
    from collections import deque

    print(f"[EEGProc] 启动，串口: {port} @ {baudrate}")

    # -------- 加载纯Python模型 --------
    eeg_score_func = None
    try:
        from model_eeg import score as eeg_score
        eeg_score_func = eeg_score
        print("[EEGProc] m2cgen 纯净版 EEG 模型加载成功")
    except ImportError as e:
        print(f"[EEGProc] m2cgen 模型加载失败: {e}。请确保 model_eeg.py 在同级目录下。")

    # -------- 打开串口 --------
    ser = None
    try:
        ser = serial.Serial(port=port, baudrate=baudrate, timeout=1)
        print(f"[EEGProc] 串口已连接: {port}")
    except Exception as e:
        print(f"[EEGProc] 串口连接失败: {e}")

    # -------- 解析器状态 --------
    parse_state = 'SYNC1'
    payload_length = 0
    payload = []
    payload_sum = 0
    raw_batch = []
    BATCH_SIZE = 10

    # -------- 推理缓冲 (严格对标PC端滑动窗口) --------
    WINDOW_SIZE = 512
    predict_buffer = deque(maxlen=WINDOW_SIZE)

    while not stop_event.is_set():
        if ser is None or not ser.is_open:
            time.sleep(0.1)
            continue

        try:
            waiting = ser.in_waiting
            if waiting > 0:
                data = ser.read(waiting)
                for byte_val in data:
                    # ---- TGAM协议解析 ----
                    parse_state, payload_length, payload, payload_sum, raw_batch = _parse_byte(
                        byte_val,
                        parse_state, payload_length, payload, payload_sum,
                        raw_batch, BATCH_SIZE,
                        raw_wave_queue, power_queue, attention_queue, meditation_queue,
                        predict_buffer, WINDOW_SIZE,
                        result_queue, eeg_score_func
                    )
            else:
                time.sleep(0.001)
        except Exception as e:
            print(f"[EEGProc] 读取错误: {e}")
            time.sleep(0.1)

    if ser and ser.is_open:
        ser.close()
    print("[EEGProc] 已退出")


def _parse_byte(b, state, payload_length, payload, payload_sum,
                raw_batch, batch_size,
                raw_wave_queue, power_queue, attention_queue, meditation_queue,
                predict_buffer, window_size,
                result_queue, score_func):
    if state == 'SYNC1':
        if b == 0xAA:
            state = 'SYNC2'
    elif state == 'SYNC2':
        if b == 0xAA:
            state = 'PLENGTH'
        else:
            state = 'SYNC1'
    elif state == 'PLENGTH':
        if b > 169:
            state = 'SYNC1'
        else:
            payload_length = b
            payload = []
            payload_sum = 0
            state = 'PAYLOAD'
    elif state == 'PAYLOAD':
        payload.append(b)
        payload_sum += b
        if len(payload) == payload_length:
            state = 'CHECKSUM'
    elif state == 'CHECKSUM':
        calculated_checksum = (~payload_sum) & 0xFF
        if b == calculated_checksum:
            raw_batch = _parse_payload(
                payload, raw_batch, batch_size,
                raw_wave_queue, power_queue, attention_queue, meditation_queue,
                predict_buffer, window_size,
                result_queue, score_func
            )
        state = 'SYNC1'

    return state, payload_length, payload, payload_sum, raw_batch


def _parse_payload(payload, raw_batch, batch_size,
                   raw_wave_queue, power_queue, attention_queue, meditation_queue,
                   predict_buffer, window_size,
                   result_queue, score_func):
    i = 0
    while i < len(payload):
        code = payload[i]
        i += 1

        if code == 0x80:  # Raw Data
            vlen = payload[i]; i += 1
            if vlen == 2:
                high, low = payload[i], payload[i + 1]
                raw = (high << 8) | low
                # 严格对标 PC 端补码转换
                if raw >= 32768:
                    raw -= 65536
                    
                raw_batch.append(raw)
                predict_buffer.append(raw)

                if len(raw_batch) >= batch_size:
                    _put_nowait(raw_wave_queue, list(raw_batch))
                    raw_batch = []

                # 严格对标 PC 端滑动窗口逻辑
                if len(predict_buffer) == window_size:
                    if score_func is not None:
                        label, prob = _infer_eeg(score_func, list(predict_buffer))
                        
                        # 增加打印提示功能
                        if label == 1:
                            print(f"[EEGProc] 检测到非平静状态(皱眉)！(概率: {prob:.2f})")
                            
                        _put_nowait(result_queue, (label, prob))
                    
                    # 滑动窗口：弹出前半部分 (步长 256)
                    for _ in range(window_size // 2):
                        predict_buffer.popleft()
            i += vlen

        elif code == 0x83:  # EEG Power
            vlen = payload[i]; i += 1
            if vlen == 24:
                bands = ['Delta', 'Theta', 'LowAlpha', 'HighAlpha',
                         'LowBeta', 'HighBeta', 'LowGamma', 'MidGamma']
                power_data = {}
                for j, band in enumerate(bands):
                    val = (payload[i] << 16) | (payload[i + 1] << 8) | payload[i + 2]
                    power_data[band] = val
                    i += 3
                _put_nowait(power_queue, power_data)
            else:
                i += vlen

        elif code == 0x04:  # Attention
            _put_nowait(attention_queue, payload[i])
            i += 1

        elif code == 0x05:  # Meditation
            _put_nowait(meditation_queue, payload[i])
            i += 1

        elif code == 0x02:  # Poor Signal
            i += 1

        else:
            if code > 0x7F and i < len(payload):
                vlen = payload[i]
                i += (1 + vlen)

    return raw_batch


def _infer_eeg(score_func, raw_data):
    """极速纯 Python 特征提取与推理流程"""
    import numpy as np
    data_array = np.array(raw_data)
    d_min, d_max = np.min(data_array), np.max(data_array)
    d_range = (d_max - d_min) if (d_max - d_min) > 0 else 1
    center = (d_max + d_min) / 2
    normalized = (data_array - center) / (d_range / 2)
    
    window = np.hanning(len(data_array))
    fft_result = np.abs(np.fft.rfft(normalized * window))
    f_max = np.max(fft_result) if np.max(fft_result) > 0 else 1
    fft_normalized = fft_result / f_max
    
    features = fft_normalized.tolist()
    
    # 调用 m2cgen 生成的纯 Python 函数
    raw_scores = score_func(features)
    
    # 解析 m2cgen 输出
    if isinstance(raw_scores, (list, tuple, np.ndarray)) and len(raw_scores) >= 2:
        total = sum(raw_scores)
        motion_prob = float(raw_scores[1] / total) if total > 0 else 0.0
        pred_label = 1 if motion_prob >= 0.5 else 0
    else:
        val_score = float(raw_scores)
        pred_label = 1 if val_score > 0.5 else 0
        motion_prob = val_score
        
    return pred_label, motion_prob


def _put_nowait(q, item):
    if q.full():
        try:
            q.get_nowait()
        except Exception:
            pass
    try:
        q.put_nowait(item)
    except Exception:
        pass