"""用 SIFT 描述子和双向一致匹配展示两张图片的对应点。"""
import argparse
from pathlib import Path

import cv2

from preprocess import read_image, save_image


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 SIFT 对两张图片进行特征检测与匹配")
    parser.add_argument("image1", type=Path)
    parser.add_argument("image2", type=Path)
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--show", type=int, default=50, help="显示距离最小的匹配数")
    parser.add_argument("--output", type=Path, default=Path("results/2.4"))
    args = parser.parse_args()
    if args.max_features <= 0 or args.show <= 0:
        parser.error("--max-features 和 --show 都需要大于 0")

    images = [read_image(args.image1), read_image(args.image2)]
    sift = cv2.SIFT_create(nfeatures=args.max_features)
    features = [sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None) for img in images]
    (keypoints1, descriptors1), (keypoints2, descriptors2) = features
    if descriptors1 is None or descriptors2 is None:
        raise ValueError("至少一张图片没有检测到可用特征，请尝试纹理更丰富的图片。")

    # 先把两图各自的特征点画在原图上，方便和 ORB 的结果对照。
    args.output.mkdir(parents=True, exist_ok=True)
    for index, (image, keypoints) in enumerate(zip(images, (keypoints1, keypoints2)), 1):
        marked = cv2.drawKeypoints(image, keypoints, None, color=(0, 0, 255))
        save_image(args.output / f"image{index}_sift.png", marked)

    # SIFT 描述子是浮点数，用欧氏距离（L2）比较；ORB 是二进制描述子，才用汉明距离。
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    matches = sorted(matcher.match(descriptors1, descriptors2), key=lambda match: match.distance)
    if not matches:
        raise ValueError("没有找到匹配点，请更换具有重叠区域的图片。")
    shown = matches[:args.show]
    result = cv2.drawMatches(images[0], keypoints1, images[1], keypoints2, shown, None,
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    save_image(args.output / "sift_matches.png", result)
    print(f"特征点数量：{len(keypoints1)}、{len(keypoints2)}")
    print(f"双向一致的匹配数量：{len(matches)}；图中显示：{len(shown)}")
    print(f"显示的匹配距离范围：{shown[0].distance:.2f}–{shown[-1].distance:.2f}")
    print(f"结果目录：{args.output.resolve()}")


if __name__ == "__main__":
    main()
