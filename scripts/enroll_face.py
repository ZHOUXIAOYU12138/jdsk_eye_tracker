#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立的人脸特征录入脚本 (多模板优化版)
按下 's' 键后，会自动间隔采集 5 张人脸特征，以提高后续识别的鲁棒性。
"""

import cv2
import numpy as np
import onnxruntime as ort
import os
import time

def normalize_landmarks(landmarks_tensor):
    points = landmarks_tensor.flatten().reshape(-1, 3)
    center = np.mean(points, axis=0)
    points = points - center
    max_dist = np.max(np.linalg.norm(points, axis=1))
    if max_dist > 0:
        points = points / max_dist
    return points.flatten()

def generate_anchors():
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

def decode_blazeface(outputs, img_w, img_h, anchors, score_threshold=0.7):
    if len(outputs) < 2: return None
    if outputs[0].shape[-1] == 1:
        raw_scores = outputs[0][0, :, 0]
        raw_boxes = outputs[1][0]
    else:
        raw_boxes = outputs[0][0]
        raw_scores = outputs[1][0, :, 0]

    scores = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -10, 10)))
    valid_idx = np.where(scores > score_threshold)[0]
    if len(valid_idx) == 0: return None
        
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

def main():
    providers = ['CPUExecutionProvider']
    try:
        detector_session = ort.InferenceSession("model/face_detector.onnx", providers=providers)
        landmark_session = ort.InferenceSession("model/face_landmarks.onnx", providers=providers)
        print("成功加载 ONNX 模型")
    except Exception as e:
        print(f"加载模型失败: {e}")
        return

    anchors = generate_anchors()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return

    print("\n" + "="*50)
    print("多模板人脸录入系统已启动！")
    print("按下 's' 键 -> 开始连续采集 5 张人脸特征")
    print("建议在采集期间微微转动头部（左右/上下）")
    print("按下 'q' 键 -> 退出程序")
    print("="*50 + "\n")

    is_enrolling = False
    enroll_features = []
    last_capture_time = 0

    while True:
        ret, frame = cap.read()
        if not ret: continue

        h, w, _ = frame.shape
        current_feature = None
        
        input_size = 128
        resized = cv2.resize(frame, (input_size, input_size))
        img_data = (resized.astype(np.float32) / 127.5) - 1.0
        img_data = img_data[np.newaxis, ...]

        det_inputs = {detector_session.get_inputs()[0].name: img_data}
        det_outputs = detector_session.run(None, det_inputs)
        bbox = decode_blazeface(det_outputs, w, h, anchors)
        
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))
            
            if x2 - x1 > 20 and y2 - y1 > 20:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                face_roi = frame[y1:y2, x1:x2]
                
                if face_roi.size > 0:
                    lm_resized = cv2.resize(face_roi, (256, 256))
                    lm_data = (lm_resized.astype(np.float32) / 255.0)[np.newaxis, ...]
                    lm_inputs = {landmark_session.get_inputs()[0].name: lm_data}
                    lm_outputs = landmark_session.run(None, lm_inputs)
                    current_feature = normalize_landmarks(lm_outputs[0])
                    
                    if is_enrolling:
                        current_time = time.time()
                        # 每隔 0.3 秒抓取一张，给用户微微转头的时间
                        if current_time - last_capture_time > 0.3:
                            enroll_features.append(current_feature)
                            last_capture_time = current_time
                            print(f"已采集: {len(enroll_features)} / 5")
                        
                        cv2.putText(frame, f"Capturing {len(enroll_features)}/5...", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        
                        if len(enroll_features) >= 5:
                            save_path = "target_face_feature.npy"
                            np.save(save_path, np.array(enroll_features))
                            print(f"\n[成功] 5张人脸特征已保存至: {os.path.abspath(save_path)}")
                            break
                    else:
                        cv2.putText(frame, "Ready (Press 's')", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Face Enrollment", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and not is_enrolling:
            is_enrolling = True
            print("\n开始采集，请保持面部在框内，可微微转动头部...")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()