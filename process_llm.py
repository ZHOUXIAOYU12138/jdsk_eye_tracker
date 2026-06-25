# -*- coding: utf-8 -*-
"""
LLM子进程 - 独立进程运行
负责：接收主进程的 prompt → 请求本地 LLM → 去除 think 标签 → 将结果放入队列
"""

import time
import re

def llm_process_main(
    req_queue,     # 从主进程接收 prompt (str)
    res_queue,     # 向主进程发送回复 (str)
    stop_event,
    host="http://localhost:11434",
    model_name="deepseek-r1-1.5b"
):
    """LLM子进程入口"""
    import requests
    
    print(f"[LLMProc] 启动，模型: {model_name} @ {host}")
    
    api_url = f"{host}/api/chat"
    
    while not stop_event.is_set():
        if not req_queue.empty():
            try:
                prompt = req_queue.get_nowait()
                print(f"[LLMProc] 收到请求: {prompt}")
                
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False
                }
                
                try:
                    response = requests.post(api_url, json=payload, timeout=120)
                    response.raise_for_status()
                    result = response.json()
                    content = result.get("message", {}).get("content", "")
                    
                    # 去除 <think>...</think> 标签及其内容
                    content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
                    
                    if res_queue.full():
                        try:
                            res_queue.get_nowait()
                        except Exception:
                            pass
                    res_queue.put_nowait(content)
                    print(f"[LLMProc] 回复已生成")
                    
                except requests.exceptions.ConnectionError:
                    res_queue.put_nowait("错误：无法连接到 Ollama 服务。")
                except requests.exceptions.Timeout:
                    res_queue.put_nowait("错误：模型响应超时。")
                except Exception as e:
                    res_queue.put_nowait(f"发生未知错误：{str(e)}")
                    
            except Exception:
                pass
        else:
            time.sleep(0.1)
            
    print("[LLMProc] 已退出")