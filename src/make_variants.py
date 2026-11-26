"""生成实验 2.5 用的缩放图和纯色图。"""
from pathlib import Path

import cv2
import numpy as np

from preprocess import read_image, save_image


def main() -> None:
    folder = Path("examples")
    right = read_image(folder / "sample_right.png")

    # 右图缩小到 0.6 倍，尺寸变成 312×216，用来观察缩放对匹配的影响。
    scaled = cv2.resize(right, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    save_image(folder / "sample_right_scaled.png", scaled)

    # 纯色图没有纹理，用来测试两种方法在平坦输入上的表现。
    flat = np.full((360, 520, 3), (40, 40, 40), dtype=np.uint8)
    save_image(folder / "sample_flat.png", flat)

    print(f"缩放图：{scaled.shape[1]}×{scaled.shape[0]}，保存在 examples/sample_right_scaled.png")
    print("纯色图：520×360，保存在 examples/sample_flat.png")


if __name__ == "__main__":
    main()
