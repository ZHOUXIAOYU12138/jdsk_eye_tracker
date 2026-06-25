# -*- coding: utf-8 -*-
"""
眼动摄像头子进程 - 独立进程运行
负责：读取眼动摄像头 → 提取瞳孔/眼球中心坐标 → 将结果坐标放入队列
"""

import cv2
import numpy as np
import time

def eye_camera_process_main(
    frame_queue,        # 向UI发送帧 (bytes) (如果UI不需要显示眼动画面，可以不消费此队列)
    detected_queue,     # 向主进程发送检测到的瞳孔原始坐标 (cx, cy)
    cmd_queue,          # 从主进程接收命令 ('stop')
    camera_index=0,
    stop_event=None,
):
    """
    眼动摄像头进程入口函数。
    """
    import cv2
    import numpy as np
    import time

    print(f"[EyeCameraProc] 启动，眼动摄像头索引: {camera_index}")

    # -------- 打开眼动摄像头 --------
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_counter = 0

    while True:
        # 检查停止信号
        if stop_event is not None and stop_event.is_set():
            break

        # 检查命令队列（非阻塞）
        if not cmd_queue.empty():
            try:
                cmd = cmd_queue.get_nowait()
                if cmd == 'stop':
                    break
            except Exception:
                pass

        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame_counter += 1

        # 每一帧都进行瞳孔提取 (眼动需要高帧率，所以不跳帧)
        frame = _process_pupil_detection(frame, detected_queue)

        # 每2帧编码一次发给UI（约15-30fps），用于调试显示
        if frame_counter % 2 == 0:
            try:
                # 缩小分辨率再编码，降低队列传输压力
                small = cv2.resize(frame, (320, 240))
                ret_enc, buf = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 60])
                if ret_enc:
                    if frame_queue.full():
                        try:
                            frame_queue.get_nowait()
                        except Exception:
                            pass
                    frame_queue.put_nowait(buf.tobytes())
            except Exception:
                pass

    cap.release()
    print("[EyeCameraProc] 已退出")


def _process_pupil_detection(frame, detected_queue):
    """
    执行瞳孔/眼球中心检测，提取坐标并发送到队列
    """
    import cv2
    
    # 1. 转换为灰度图
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 2. 高斯模糊，减少噪点
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    
    # 3. 寻找最暗点（通常瞳孔是画面中最暗的区域）
    # 方案 A: 简单的 minMaxLoc (速度极快，适合特写镜头)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(blurred)
    cx, cy = min_loc
    
    # 方案 B: 阈值化 + 轮廓提取 (更精确，可过滤假暗点)
    # 取最暗值加上一个容差作为阈值
    _, thresh = cv2.threshold(blurred, min_val + 15, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # 找到面积最大的暗区轮廓
        largest_contour = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest_contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

    # 绘制十字准星标记瞳孔位置 (用于调试画面)
    cv2.drawMarker(frame, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
    cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)

    # 非阻塞发送原始坐标给 EyeProc
    if detected_queue.full():
        try:
            detected_queue.get_nowait()
        except Exception:
            pass
    try:
        detected_queue.put_nowait((cx, cy))
    except Exception:
        pass

    return frame