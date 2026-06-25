# -*- coding: utf-8 -*-
"""
EMG子进程 - 独立进程运行 (m2cgen 极速纯净版)
负责：串口读取 → 缓冲 → 严格对标PC端FFT预处理 → 纯Python极速推理 → 结果入队
"""

import time

def emg_process_main(
    raw_queue,       # 向UI发送原始归一化样本 list[float]
    rms_queue,       # 向UI发送RMS值 float
    fft_queue,       # 向UI发送FFT数据 list[float]
    result_queue,    # 向主进程发送推理结果 (label:int, prob:float)
    coord_queue,     # 从主进程接收坐标 (x, y)，转发到串口
    stop_event,
    port='/dev/ttyUSB0',
    baudrate=115200,
):
    import serial
    import numpy as np
    from collections import deque

    print(f"[EMGProc] 启动，串口: {port} @ {baudrate}")

    # -------- 加载纯Python模型 --------
    emg_score_func = None
    try:
        from model_emg import score as emg_score
        emg_score_func = emg_score
        print("[EMGProc] m2cgen 纯净版 EMG 模型加载成功")
    except ImportError as e:
        print(f"[EMGProc] m2cgen 模型加载失败: {e}。请确保 model_emg.py 在同级目录下。")

    # -------- 打开串口 --------
    ser = None
    try:
        ser = serial.Serial(
            port=port, baudrate=baudrate, timeout=0.01,
            bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE
        )
        print(f"[EMGProc] 串口已连接: {port}")
    except Exception as e:
        print(f"[EMGProc] 串口连接失败: {e}")

    WINDOW_SIZE = 256
    STEP_SIZE = 128
    
    # 使用 bytearray 替代低效的字符串拼接
    buffer_bytes = bytearray()
    emg_buffer = deque(maxlen=WINDOW_SIZE)

    while not stop_event.is_set():
        if ser and ser.is_open:
            # 1. 快速写入坐标
            while not coord_queue.empty():
                try:
                    x, y = coord_queue.get_nowait()
                    ser.write(f"{x},{y}\n".encode('ascii'))
                except Exception:
                    pass

            # 2. 极速读取与解析
            try:
                waiting = ser.in_waiting
                if waiting > 0:
                    buffer_bytes.extend(ser.read(waiting))
                    
                    # 如果存在换行符，进行批量分割
                    if b'\n' in buffer_bytes:
                        lines = buffer_bytes.split(b'\n')
                        # 最后一个元素是不完整的半行，保留到下一次
                        buffer_bytes = bytearray(lines.pop())
                        
                        for line in lines:
                            line = line.strip()
                            if not line:
                                continue
                            
                            # 极速解析：直接转 ascii 并判断前缀，抛弃慢速正则
                            try:
                                s = line.decode('ascii')
                                if s.startswith('1='):
                                    val = int(s[2:])
                                    emg_buffer.append(val)

                                    # 3. 缓冲区满时推理
                                    if len(emg_buffer) == WINDOW_SIZE:
                                        data_array = np.array(emg_buffer)

                                        # 特征提取
                                        d_min, d_max = np.min(data_array), np.max(data_array)
                                        d_range = d_max - d_min if d_max - d_min > 0 else 1
                                        center = (d_max + d_min) / 2
                                        normalized = (data_array - center) / (d_range / 2)

                                        window = np.hanning(WINDOW_SIZE)
                                        windowed = normalized * window
                                        fft_result = np.abs(np.fft.rfft(windowed))

                                        f_max = np.max(fft_result) if np.max(fft_result) > 0 else 1
                                        fft_normalized = fft_result / f_max

                                        # 极速纯 Python 模型推理
                                        if emg_score_func is not None:
                                            features = fft_normalized.tolist()
                                            raw_scores = emg_score_func(features)
                                            
                                            # 解析 m2cgen 输出
                                            if isinstance(raw_scores, (list, tuple, np.ndarray)) and len(raw_scores) >= 2:
                                                total = sum(raw_scores)
                                                motion_prob = float(raw_scores[1] / total) if total > 0 else 0.0
                                                pred_label = 1 if motion_prob >= 0.5 else 0
                                            else:
                                                val_score = float(raw_scores)
                                                pred_label = 1 if val_score > 0.5 else 0
                                                motion_prob = val_score
                                            
                                            # 增加打印提示功能
                                            if pred_label == 1:
                                                print(f"[EMGProc] 检测到手指晃动！(概率: {motion_prob:.2f})")
                                                
                                            _put_nowait(result_queue, (pred_label, motion_prob))

                                        # RMS
                                        raw_centered = data_array - np.mean(data_array)
                                        rms_val = float(np.sqrt(np.mean(raw_centered ** 2)))
                                        _put_nowait(rms_queue, rms_val)

                                        # UI 数据
                                        _put_nowait(fft_queue, fft_normalized.tolist())
                                        _put_nowait(raw_queue, normalized.tolist())

                                        # 窗口滑动
                                        for _ in range(STEP_SIZE):
                                            emg_buffer.popleft()

                            except Exception:
                                pass
                else:
                    time.sleep(0.005)
            except Exception as e:
                print(f"[EMGProc] 串口读取错误: {e}")
                time.sleep(0.1)
        else:
            time.sleep(0.01)

    if ser and ser.is_open:
        ser.close()
    print("[EMGProc] 已退出")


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