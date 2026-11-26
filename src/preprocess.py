"""读取两张图片，生成灰度图和对比图。"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"图片不存在：{path}")
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片，请检查文件格式：{path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"无法生成图片：{path}")
    encoded.tofile(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="读取两张图片并转换为灰度图")
    parser.add_argument("image1", type=Path)
    parser.add_argument("image2", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/2.1"))
    args = parser.parse_args()

    # 两张图片都读取成功后再创建结果，避免一张失败时留下不完整的输出。
    images = [read_image(args.image1), read_image(args.image2)]
    args.output.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images, 1):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        comparison = np.hstack((image, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)))
        save_image(args.output / f"image{index}_gray.png", gray)
        save_image(args.output / f"image{index}_comparison.png", comparison)
        height, width = gray.shape
        print(f"图片 {index}: {width} x {height}，彩色 {image.shape[2]} 通道 -> 灰度 1 通道")
    print(f"结果目录：{args.output.resolve()}")


if __name__ == "__main__":
    main()
