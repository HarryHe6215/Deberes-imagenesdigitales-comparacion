"""用 ORB 描述子和双向一致匹配展示两张图片的对应点。"""
import argparse
from pathlib import Path

import cv2

from preprocess import read_image, save_image


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 ORB 对两张图片进行特征匹配")
    parser.add_argument("image1", type=Path)
    parser.add_argument("image2", type=Path)
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--show", type=int, default=50, help="显示距离最小的匹配数")
    parser.add_argument("--output", type=Path, default=Path("results/2.3"))
    args = parser.parse_args()
    if args.max_features <= 0 or args.show <= 0:
        parser.error("--max-features 和 --show 都需要大于 0")

    images = [read_image(args.image1), read_image(args.image2)]
    orb = cv2.ORB_create(nfeatures=args.max_features)
    features = [orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None) for img in images]
    (keypoints1, descriptors1), (keypoints2, descriptors2) = features
    if descriptors1 is None or descriptors2 is None:
        raise ValueError("至少一张图片没有检测到可用特征，请尝试纹理更丰富的图片。")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(descriptors1, descriptors2), key=lambda match: match.distance)
    if not matches:
        raise ValueError("没有找到匹配点，请更换具有重叠区域的图片。")
    shown = matches[:args.show]
    result = cv2.drawMatches(images[0], keypoints1, images[1], keypoints2, shown, None,
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    args.output.mkdir(parents=True, exist_ok=True)
    save_image(args.output / "orb_matches.png", result)
    print(f"特征点数量：{len(keypoints1)}、{len(keypoints2)}")
    print(f"双向一致的匹配数量：{len(matches)}；图中显示：{len(shown)}")
    print(f"显示的匹配距离范围：{shown[0].distance:.0f}–{shown[-1].distance:.0f}")
    print(f"结果：{(args.output / 'orb_matches.png').resolve()}")


if __name__ == "__main__":
    main()
