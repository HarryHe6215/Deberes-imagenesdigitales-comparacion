"""用 RANSAC 剔除 ORB/SIFT 初始匹配中的错误匹配。"""
import argparse
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from preprocess import read_image, save_image


def timed(func, repeats: int):
    """重复运行 func，返回最后一次结果和中位耗时（毫秒）。"""
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = func()
        samples.append((time.perf_counter() - start) * 1000)
    return result, statistics.median(samples)


def detect(detector, image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return detector.detectAndCompute(gray, None)


def draw_matches(images, keypoints1, keypoints2, matches, colors, path):
    """把两张图并排，按颜色画匹配线。"""
    height1, width1 = images[0].shape[:2]
    height2, width2 = images[1].shape[:2]
    canvas = np.zeros((max(height1, height2), width1 + width2, 3), dtype=np.uint8)
    canvas[:height1, :width1] = images[0]
    canvas[:height2, width1:] = images[1]
    for match, color in zip(matches, colors):
        point1 = tuple(np.round(keypoints1[match.queryIdx].pt).astype(int))
        point2 = tuple((np.round(keypoints2[match.trainIdx].pt) + [width1, 0]).astype(int))
        cv2.line(canvas, point1, point2, color, 1, cv2.LINE_AA)
    save_image(path, canvas)


def run_method(name, detector, norm_type, images, threshold, output, repeats):
    keypoints1, descriptors1 = detect(detector, images[0])
    keypoints2, descriptors2 = detect(detector, images[1])
    if descriptors1 is None or descriptors2 is None:
        raise ValueError(f"{name}：至少一张图没有检测到特征点，无法匹配。")

    matcher = cv2.BFMatcher(norm_type, crossCheck=True)
    matches = sorted(matcher.match(descriptors1, descriptors2), key=lambda m: m.distance)
    if len(matches) < 4:
        raise ValueError(f"{name}：匹配少于 4 对，无法估计单应矩阵。")

    src = np.float32([keypoints1[m.queryIdx].pt for m in matches])
    dst = np.float32([keypoints2[m.trainIdx].pt for m in matches])
    homography, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
    _, ransac_ms = timed(lambda: cv2.findHomography(src, dst, cv2.RANSAC, threshold), repeats)
    if homography is None or inlier_mask is None:
        raise ValueError(f"{name}：RANSAC 没有找到可用的单应矩阵。")
    inlier_mask = inlier_mask.ravel().astype(bool)

    output.mkdir(parents=True, exist_ok=True)
    # 筛选前：全部匹配画成灰线。
    draw_matches(images, keypoints1, keypoints2, matches,
                 [(180, 180, 180)] * len(matches), output / f"{name.lower()}_before.png")
    # 筛选后：内点绿线，外点红线。
    draw_matches(images, keypoints1, keypoints2, matches,
                 [(0, 200, 0) if ok else (0, 0, 255) for ok in inlier_mask],
                 output / f"{name.lower()}_after.png")

    inliers = int(inlier_mask.sum())
    return {
        "name": name,
        "keypoints": (len(keypoints1), len(keypoints2)),
        "matches": len(matches),
        "inliers": inliers,
        "outliers": len(matches) - inliers,
        "ratio": inliers / len(matches),
        "ransac_ms": ransac_ms,
        "homography": homography,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="用 RANSAC 剔除 ORB/SIFT 匹配中的错误匹配")
    parser.add_argument("image1", type=Path)
    parser.add_argument("image2", type=Path)
    parser.add_argument("--method", choices=["orb", "sift", "both"], default="both")
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=5.0, help="RANSAC 重投影误差阈值（像素）")
    parser.add_argument("--repeats", type=int, default=5, help="RANSAC 计时重复次数")
    parser.add_argument("--output", type=Path, default=Path("results/3.1"))
    args = parser.parse_args()
    if args.max_features <= 0 or args.threshold <= 0 or args.repeats < 1:
        parser.error("--max-features、--threshold 和 --repeats 都需要大于 0")

    images = [read_image(args.image1), read_image(args.image2)]
    methods = []
    if args.method in ("orb", "both"):
        methods.append(("ORB", cv2.ORB_create(nfeatures=args.max_features), cv2.NORM_HAMMING))
    if args.method in ("sift", "both"):
        methods.append(("SIFT", cv2.SIFT_create(nfeatures=args.max_features), cv2.NORM_L2))

    results = [run_method(name, detector, norm, images, args.threshold, args.output, args.repeats)
               for name, detector, norm in methods]

    lines = [
        f"# {args.image1.name} vs {args.image2.name}",
        "",
        f"RANSAC 重投影误差阈值：{args.threshold} 像素；计时为 {args.repeats} 次重复的中位数。",
        "",
        "| 方法 | 特征点（图1/图2） | 初始匹配 | 内点 | 外点 | 内点比例 | RANSAC 耗时(ms) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        kp1, kp2 = result["keypoints"]
        lines.append(
            f"| {result['name']} | {kp1}/{kp2} | {result['matches']} | {result['inliers']} | "
            f"{result['outliers']} | {result['ratio']:.1%} | {result['ransac_ms']:.2f} |"
        )
    lines.append("")
    for result in results:
        lines.append(f"{result['name']} 估计的单应矩阵：")
        lines.append("")
        lines.append("```")
        lines.append(np.array2string(result["homography"], precision=4, suppress_small=True))
        lines.append("```")
        lines.append("")
    (args.output / "stats.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"结果目录：{args.output.resolve()}")


if __name__ == "__main__":
    main()
