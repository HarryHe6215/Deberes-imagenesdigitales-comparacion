"""在两张图片中分别检测并绘制 ORB 特征点。"""
import argparse
from pathlib import Path

import cv2

from preprocess import read_image, save_image


def main() -> None:
    parser = argparse.ArgumentParser(description="检测两张图片中的 ORB 特征点")
    parser.add_argument("image1", type=Path)
    parser.add_argument("image2", type=Path)
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("results/2.2"))
    args = parser.parse_args()
    if args.max_features <= 0:
        parser.error("--max-features 必须大于 0")

    images = [read_image(args.image1), read_image(args.image2)]
    detector = cv2.ORB_create(nfeatures=args.max_features)
    args.output.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images, 1):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints = detector.detect(gray, None)
        result = cv2.drawKeypoints(image, keypoints, None, color=(0, 0, 255))
        save_image(args.output / f"image{index}_orb.png", result)
        print(f"图片 {index}：检测到 {len(keypoints)} 个特征点（上限 {args.max_features}）")
    print(f"结果目录：{args.output.resolve()}")


if __name__ == "__main__":
    main()
