"""用 RANSAC 估计的单应矩阵把右图对齐到左图。"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from preprocess import read_image, save_image


def detect(detector, image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return detector.detectAndCompute(gray, None)


def estimate_homography(images, detector, norm_type, threshold):
    keypoints1, descriptors1 = detect(detector, images[0])
    keypoints2, descriptors2 = detect(detector, images[1])
    if descriptors1 is None or descriptors2 is None:
        raise ValueError("至少一张图没有检测到特征点。")
    matcher = cv2.BFMatcher(norm_type, crossCheck=True)
    matches = sorted(matcher.match(descriptors1, descriptors2), key=lambda m: m.distance)
    if len(matches) < 4:
        raise ValueError("匹配少于 4 对，无法估计单应矩阵。")
    src = np.float32([keypoints1[m.queryIdx].pt for m in matches])
    dst = np.float32([keypoints2[m.trainIdx].pt for m in matches])
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
    if homography is None or mask is None:
        raise ValueError("RANSAC 没有找到可用的单应矩阵。")
    return homography, int(mask.sum()), len(matches)


def add_labels(panels, labels, gap=8, bar_height=30):
    """把多张图横向拼起来，上面留一条白条写英文标签。"""
    width = sum(panel.shape[1] for panel in panels) + gap * (len(panels) - 1)
    height = panels[0].shape[0]
    canvas = np.full((height + bar_height, width, 3), 255, dtype=np.uint8)
    x = 0
    for panel, label in zip(panels, labels):
        canvas[bar_height:bar_height + height, x:x + panel.shape[1]] = panel
        cv2.putText(canvas, label, (x + 6, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 1, cv2.LINE_AA)
        x += panel.shape[1] + gap
    return canvas


def run_method(name, detector, norm_type, images, threshold, output):
    homography, inliers, total = estimate_homography(images, detector, norm_type, threshold)
    height1, width1 = images[0].shape[:2]
    homography_inv = np.linalg.inv(homography)
    warped = cv2.warpPerspective(images[1], homography_inv, (width1, height1))

    # 用白色掩码 warp，得到右图在左图坐标系里的有效区域。
    valid_mask = cv2.warpPerspective(
        np.full(images[1].shape[:2], 255, dtype=np.uint8),
        homography_inv, (width1, height1),
    )
    overlap = valid_mask > 0
    overlap_pixels = int(overlap.sum())
    if overlap_pixels == 0:
        raise ValueError(f"{name}：对齐后没有有效重叠区域。")

    gray_diff = cv2.cvtColor(cv2.absdiff(images[0], warped), cv2.COLOR_BGR2GRAY)
    mean_diff = float(gray_diff[overlap].mean())

    overlay = cv2.addWeighted(images[0], 0.5, warped, 0.5, 0)

    # 裁到重叠区域的包围盒，方便三栏对比。
    ys, xs = np.where(overlap)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    left_crop = images[0][y0:y1, x0:x1]
    warped_crop = warped[y0:y1, x0:x1]
    blend_crop = cv2.addWeighted(left_crop, 0.5, warped_crop, 0.5, 0)

    output.mkdir(parents=True, exist_ok=True)
    save_image(output / f"{name.lower()}_warped.png", warped)
    save_image(output / f"{name.lower()}_overlay.png", overlay)
    comparison = add_labels(
        [left_crop, warped_crop, blend_crop],
        ["Left (overlap)", "Warped right", "Blend 50/50"],
    )
    save_image(output / f"{name.lower()}_comparison.png", comparison)

    return {
        "name": name,
        "inliers": inliers,
        "matches": total,
        "overlap_pixels": overlap_pixels,
        "mean_diff": mean_diff,
        "homography": homography,
        "crop_size": (x1 - x0, y1 - y0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="用单应矩阵把右图对齐到左图")
    parser.add_argument("image1", type=Path)
    parser.add_argument("image2", type=Path)
    parser.add_argument("--method", choices=["orb", "sift", "both"], default="both")
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=5.0, help="RANSAC 重投影误差阈值（像素）")
    parser.add_argument("--output", type=Path, default=Path("results/3.2"))
    args = parser.parse_args()
    if args.max_features <= 0 or args.threshold <= 0:
        parser.error("--max-features 和 --threshold 都需要大于 0")

    images = [read_image(args.image1), read_image(args.image2)]
    methods = []
    if args.method in ("orb", "both"):
        methods.append(("ORB", cv2.ORB_create(nfeatures=args.max_features), cv2.NORM_HAMMING))
    if args.method in ("sift", "both"):
        methods.append(("SIFT", cv2.SIFT_create(nfeatures=args.max_features), cv2.NORM_L2))

    results = [run_method(name, detector, norm, images, args.threshold, args.output)
               for name, detector, norm in methods]

    lines = [
        f"# {args.image1.name} vs {args.image2.name}",
        "",
        f"RANSAC 阈值：{args.threshold} 像素；对齐方向：右图 → 左图。",
        "",
        "| 方法 | 匹配 | 内点 | 重叠像素 | 重叠区平均绝对差 | 重叠尺寸 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        width, height = result["crop_size"]
        lines.append(
            f"| {result['name']} | {result['matches']} | {result['inliers']} | "
            f"{result['overlap_pixels']} | {result['mean_diff']:.2f} | {width}×{height} |"
        )
    lines.append("")
    for result in results:
        lines.append(f"{result['name']} 估计的单应矩阵（左图 → 右图）：")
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
