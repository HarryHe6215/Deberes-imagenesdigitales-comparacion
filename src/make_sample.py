"""生成用于实验 2.1 的两张重叠示意图。"""
from pathlib import Path

import cv2
import numpy as np

from preprocess import save_image


def main() -> None:
    folder = Path("examples")
    folder.mkdir(exist_ok=True)
    canvas = np.full((360, 760, 3), (238, 245, 250), dtype=np.uint8)
    cv2.rectangle(canvas, (35, 50), (340, 300), (170, 110, 55), 5)
    cv2.rectangle(canvas, (130, 100), (245, 250), (60, 160, 220), -1)
    cv2.circle(canvas, (420, 160), 90, (100, 175, 65), -1)
    cv2.line(canvas, (270, 310), (650, 45), (70, 70, 200), 8)
    cv2.putText(canvas, "IMAGE 2.1", (300, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (30, 30, 30), 3)
    for x in range(40, 740, 70):
        cv2.circle(canvas, (x, 25), 8, (100, 80, 180), -1)
    save_image(folder / "sample_left.png", canvas[:, :520])
    save_image(folder / "sample_right.png", canvas[:, 240:])
    print("已生成两张示意图：examples/sample_left.png 和 examples/sample_right.png")


if __name__ == "__main__":
    main()
