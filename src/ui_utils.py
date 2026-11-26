"""界面用的图片解码和编码函数。"""
import cv2
import numpy as np


def decode_upload(uploaded_file):
    """把 Streamlit 上传的文件解码成 BGR 图片；失败时返回 None。"""
    if uploaded_file is None:
        return None
    data = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def encode_png(image) -> bytes:
    """把 BGR 图片编码成 PNG 字节，供下载按钮使用。"""
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG 编码失败")
    return buffer.tobytes()
