# -*- coding: utf-8 -*-
"""
眼动映射子进程 - 独立进程运行
负责：接收原始瞳孔坐标 → 单应性矩阵映射(Homography) → 输出UI屏幕坐标
"""

import time
import os
import numpy as np
import cv2

def eye_process_main(
    q_raw_coord,     # 接收来自摄像头的原始瞳孔坐标 (cx, cy)
    q_mapped_coord,  # 向UI发送映射后的屏幕坐标 (x, y)
    q_eye_cmd,       # 接收UI发来的校准指令
    stop_event
):
    print("[EyeProc] 启动，等待坐标输入...")
    
    calib_file = 'calib_matrix.npy'
    H_matrix = None
    
    # 尝试加载历史校准数据
    if os.path.exists(calib_file):
        try:
            H_matrix = np.load(calib_file)
            print("[EyeProc] 已加载历史校准矩阵。")
        except Exception as e:
            print(f"[EyeProc] 加载校准数据失败: {e}")

    while not stop_event.is_set():
        # 1. 处理控制指令（如执行校准）
        while not q_eye_cmd.empty():
            try:
                cmd = q_eye_cmd.get_nowait()
                if cmd.get('action') == 'calibrate':
                    raw_pts = cmd.get('raw_pts')
                    screen_pts = cmd.get('screen_pts')
                    
                    if len(raw_pts) >= 4 and len(screen_pts) >= 4:
                        src = np.array(raw_pts, dtype=np.float32).reshape(-1, 1, 2)
                        dst = np.array(screen_pts, dtype=np.float32).reshape(-1, 1, 2)
                        
                        # 计算单应性矩阵
                        H, status = cv2.findHomography(src, dst)
                        if H is not None:
                            H_matrix = H
                            np.save(calib_file, H_matrix)
                            print("[EyeProc] 校准成功！矩阵已保存。")
                        else:
                            print("[EyeProc] 校准失败：无法计算矩阵。")
            except Exception as e:
                print(f"[EyeProc] 指令处理错误: {e}")

        # 2. 处理坐标映射
        try:
            waiting = q_raw_coord.qsize()
            if waiting > 0:
                # 只取最新的坐标，清空积压
                cx, cy = None, None
                while not q_raw_coord.empty():
                    cx, cy = q_raw_coord.get_nowait()
                
                if cx is not None and cy is not None:
                    if H_matrix is not None:
                        # 执行透视变换
                        pt = np.array([[[cx, cy]]], dtype=np.float32)
                        mapped_pt = cv2.perspectiveTransform(pt, H_matrix)
                        mx, my = mapped_pt[0][0]
                        _put_nowait(q_mapped_coord, (float(mx), float(my)))
                    else:
                        # 未校准时直接透传原始坐标
                        _put_nowait(q_mapped_coord, (float(cx), float(cy)))
            else:
                time.sleep(0.01)
        except Exception:
            time.sleep(0.01)

    print("[EyeProc] 已退出")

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