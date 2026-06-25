# -*- coding: utf-8 -*-
"""
摄像头子进程 - 独立进程运行，彻底脱离主进程GIL
负责：摄像头读取 → ONNX人脸检测 → 将结果坐标放入队列
"""

import cv2
import numpy as np
import onnxruntime as ort
import time
import traceback


def camera_process_main(
    frame_queue,        # 向UI发送帧 (bytes)
    detected_queue,     # 向主进程发送检测到的坐标 (x, y)
    cmd_queue,          # 从主进程接收命令 ('stop')
    camera_index=0,
    stop_event=None,
    ready_event=None,   # 【新增】初始化完成信号
):
    """
    摄像头进程入口函数。
    所有import都在函数内部，确保子进程干净初始化。
    """
    import cv2
    import numpy as np
    import onnxruntime as ort
    import time

    print(f"[CameraProc] 启动，摄像头索引: {camera_index}")

    # -------- 加载ONNX模型 (仅保留人脸检测) --------
    anchors = _generate_anchors()
    providers = ['CPUExecutionProvider']
    detector_session = None
    try:
        detector_session = ort.InferenceSession("model/face_detector.onnx", providers=providers)
        print("[CameraProc] ONNX人脸检测模型加载成功")
    except Exception as e:
        print(f"[CameraProc] 模型加载失败: {e}")

    # -------- 打开摄像头 --------
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # 【新增】检查摄像头是否成功打开
    if cap.isOpened():
        print(f"[CameraProc] 摄像头 {camera_index} 打开成功")
    else:
        print(f"[CameraProc] 摄像头 {camera_index} 打开失败！")
    
    # 【新增】通知其他进程摄像头已初始化完成
    if ready_event is not None:
        ready_event.set()
        print(f"[CameraProc] 已发送初始化完成信号")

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

        # 每帧都做人脸检测（CPU 充足，不跳帧）
        if detector_session:
            frame = _process_face_detection(frame, anchors, detector_session, detected_queue)

        # 每帧编码发给 UI（全帧，不跳帧）
        try:
            small = cv2.resize(frame, (480, 360))
            ret_enc, buf = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 90])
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
    print("[CameraProc] 已退出")


def _process_face_detection(frame, anchors, detector_session, detected_queue):
    """
    仅执行人脸检测，提取坐标并发送到队列
    """
    import numpy as np
    import cv2

    h, w, _ = frame.shape
    input_size = 128
    resized = cv2.resize(frame, (input_size, input_size))
    img_data = (resized.astype(np.float32) / 127.5) - 1.0
    img_data = img_data[np.newaxis, ...]

    # 运行检测模型
    det_inputs = {detector_session.get_inputs()[0].name: img_data}
    det_outputs = detector_session.run(None, det_inputs)
    bbox = _decode_blazeface(det_outputs, anchors, w, h)

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))

        # 过滤掉太小的误检框
        if x2 - x1 > 20 and y2 - y1 > 20:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            # 绘制检测框和中心点
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
            cv2.putText(frame, "Face Detected", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # 非阻塞发送坐标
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


def _generate_anchors():
    import numpy as np
    anchors = []
    for y in range(16):
        for x in range(16):
            cx, cy = (x + 0.5) / 16.0, (y + 0.5) / 16.0
            anchors.append([cx, cy])
            anchors.append([cx, cy])
    for y in range(8):
        for x in range(8):
            cx, cy = (x + 0.5) / 8.0, (y + 0.5) / 8.0
            for _ in range(6):
                anchors.append([cx, cy])
    return np.array(anchors, dtype=np.float32)


def _decode_blazeface(outputs, anchors, img_w, img_h, score_threshold=0.7):
    import numpy as np
    if len(outputs) < 2:
        return None
    if outputs[0].shape[-1] == 1:
        raw_scores = outputs[0][0, :, 0]
        raw_boxes = outputs[1][0]
    else:
        raw_boxes = outputs[0][0]
        raw_scores = outputs[1][0, :, 0]

    scores = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -10, 10)))
    valid_idx = np.where(scores > score_threshold)[0]
    if len(valid_idx) == 0:
        return None

    best_idx = valid_idx[np.argmax(scores[valid_idx])]
    box_reg = raw_boxes[best_idx, :4]
    anchor = anchors[best_idx]

    cx = box_reg[0] / 128.0 + anchor[0]
    cy = box_reg[1] / 128.0 + anchor[1]
    w = box_reg[2] / 128.0
    h = box_reg[3] / 128.0

    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h

    margin_x = (x2 - x1) * 0.1
    margin_y = (y2 - y1) * 0.1
    return [x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y]