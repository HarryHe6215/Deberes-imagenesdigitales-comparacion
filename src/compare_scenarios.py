"""在多种场景和 RANSAC 阈值下比较 ORB 与 SIFT 的筛选和对齐效果。"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preprocess import read_image, save_image


def make_variants(right):
    """返回 (名称, 图像, 有效掩码) 列表。"""
    height, width = right.shape[:2]
    full_mask = np.full((height, width), 255, dtype=np.uint8)
    variants = [("baseline", right, full_mask)]

    # 旋转 15°
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 15, 1.0)
    rotated = cv2.warpAffine(right, matrix, (width, height))
    rotated_mask = cv2.warpAffine(full_mask, matrix, (width, height))
    variants.append(("rot15", rotated, rotated_mask))

    # 缩放 0.6 倍
    scaled = cv2.resize(right, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    variants.append(("scale06", scaled, np.full(scaled.shape[:2], 255, dtype=np.uint8)))

    # 模糊 7×7 和 15×15
    variants.append(("blur7", cv2.GaussianBlur(right, (7, 7), 2.0), full_mask))
    variants.append(("blur15", cv2.GaussianBlur(right, (15, 15), 5.0), full_mask))

    # 透视变化：上边收窄，模拟视角变化
    src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    dst = np.float32([[0.1 * width, 0.05 * height], [0.9 * width, 0.05 * height],
                      [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    perspective = cv2.warpPerspective(right, matrix, (width, height))
    perspective_mask = cv2.warpPerspective(full_mask, matrix, (width, height))
    variants.append(("persp", perspective, perspective_mask))

    return variants


def detect(detector, image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return detector.detectAndCompute(gray, None)


def add_labels(panels, labels, gap=8, bar_height=30):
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


def run_scenario(left, right, right_mask, detector, norm_type, threshold, keep_images=False):
    keypoints1, descriptors1 = detect(detector, left)
    keypoints2, descriptors2 = detect(detector, right)
    base = {"keypoints": (len(keypoints1), len(keypoints2)),
            "matches": 0, "inliers": 0, "ratio": 0.0, "mean_diff": None}
    if descriptors1 is None or descriptors2 is None:
        return {**base, "status": "无特征点"}

    matcher = cv2.BFMatcher(norm_type, crossCheck=True)
    matches = sorted(matcher.match(descriptors1, descriptors2), key=lambda m: m.distance)
    base["matches"] = len(matches)
    if len(matches) < 4:
        return {**base, "status": "匹配不足"}

    src = np.float32([keypoints1[m.queryIdx].pt for m in matches])
    dst = np.float32([keypoints2[m.trainIdx].pt for m in matches])
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
    if homography is None or mask is None:
        return {**base, "status": "RANSAC 失败"}

    inliers = int(mask.sum())
    base["inliers"] = inliers
    base["ratio"] = inliers / len(matches)
    height1, width1 = left.shape[:2]
    homography_inv = np.linalg.inv(homography)
    warped = cv2.warpPerspective(right, homography_inv, (width1, height1))
    valid = cv2.warpPerspective(right_mask, homography_inv, (width1, height1))
    overlap = valid > 0
    if not overlap.any():
        return {**base, "status": "无重叠"}

    gray_diff = cv2.cvtColor(cv2.absdiff(left, warped), cv2.COLOR_BGR2GRAY)
    mean_diff = float(gray_diff[overlap].mean())
    base["mean_diff"] = mean_diff
    if mean_diff < 5:
        base["status"] = "对齐良好"
    elif mean_diff < 20:
        base["status"] = "对齐一般"
    else:
        base["status"] = "对齐偏差大"

    if keep_images:
        base.update({"left": left, "warped": warped, "overlap": overlap})
    return base


def save_comparison(result, output, name):
    left, warped, overlap = result["left"], result["warped"], result["overlap"]
    ys, xs = np.where(overlap)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    left_crop = left[y0:y1, x0:x1]
    warped_crop = warped[y0:y1, x0:x1]
    blend = cv2.addWeighted(left_crop, 0.5, warped_crop, 0.5, 0)
    panels = add_labels([left_crop, warped_crop, blend],
                        ["Left (overlap)", "Warped right", "Blend 50/50"])
    save_image(output / f"{name}.png", panels)


def main() -> None:
    parser = argparse.ArgumentParser(description="比较不同场景和 RANSAC 阈值下的筛选与对齐")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=Path("results/3.3"))
    args = parser.parse_args()
    if args.max_features <= 0 or args.threshold <= 0:
        parser.error("--max-features 和 --threshold 都需要大于 0")

    left = read_image(args.left)
    right = read_image(args.right)
    output = args.output
    (output / "variants").mkdir(parents=True, exist_ok=True)

    methods = [
        ("ORB", cv2.ORB_create(nfeatures=args.max_features), cv2.NORM_HAMMING),
        ("SIFT", cv2.SIFT_create(nfeatures=args.max_features), cv2.NORM_L2),
    ]
    variants = make_variants(right)

    scenario_rows = []
    for scenario, image, mask in variants:
        save_image(output / "variants" / f"right_{scenario}.png", image)
        for method_name, detector, norm in methods:
            result = run_scenario(left, image, mask, detector, norm, args.threshold, keep_images=True)
            scenario_rows.append({"scenario": scenario, "method": method_name, "result": result})
            if result.get("mean_diff") is not None:
                save_comparison(result, output, f"{scenario}_{method_name.lower()}_comparison")

    lines = [
        "# 场景对比",
        "",
        f"RANSAC 阈值：{args.threshold} 像素；对齐方向：右图 → 左图。",
        "",
        "| 场景 | 方法 | 特征点（图1/图2） | 匹配 | 内点 | 内点比例 | 对齐平均绝对差 | 状态 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in scenario_rows:
        result = row["result"]
        kp1, kp2 = result["keypoints"]
        diff = "—" if result["mean_diff"] is None else f"{result['mean_diff']:.2f}"
        lines.append(
            f"| {row['scenario']} | {row['method']} | {kp1}/{kp2} | {result['matches']} | "
            f"{result['inliers']} | {result['ratio']:.1%} | {diff} | {result['status']} |"
        )
    (output / "scenarios.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    thresholds = [1.0, 3.0, 5.0, 10.0, 20.0]
    full_mask = np.full(right.shape[:2], 255, dtype=np.uint8)
    threshold_rows = []
    for threshold in thresholds:
        for method_name, detector, norm in methods:
            result = run_scenario(left, right, full_mask, detector, norm, threshold)
            threshold_rows.append({"threshold": threshold, "method": method_name, "result": result})

    lines = [
        "# RANSAC 阈值对比",
        "",
        "| 阈值(px) | 方法 | 内点 | 内点比例 | 对齐平均绝对差 | 状态 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in threshold_rows:
        result = row["result"]
        diff = "—" if result["mean_diff"] is None else f"{result['mean_diff']:.2f}"
        lines.append(
            f"| {row['threshold']:.0f} | {row['method']} | {result['inliers']} | "
            f"{result['ratio']:.1%} | {diff} | {result['status']} |"
        )
    (output / "thresholds.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for method_name in ("ORB", "SIFT"):
        ratios = [next(r["result"]["ratio"] for r in threshold_rows
                       if r["threshold"] == t and r["method"] == method_name) for t in thresholds]
        diffs = [next(r["result"]["mean_diff"] for r in threshold_rows
                      if r["threshold"] == t and r["method"] == method_name) for t in thresholds]
        axes[0].plot(thresholds, ratios, marker="o", label=method_name)
        axes[1].plot(thresholds, [np.nan if d is None else d for d in diffs], marker="o", label=method_name)
    axes[0].set_title("Inlier ratio vs threshold")
    axes[0].set_xlabel("RANSAC threshold (px)")
    axes[0].set_ylabel("Inlier ratio")
    axes[1].set_title("Mean abs diff vs threshold")
    axes[1].set_xlabel("RANSAC threshold (px)")
    axes[1].set_ylabel("Mean abs diff (gray levels)")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "thresholds_chart.png", dpi=150)
    plt.close(fig)

    print(f"结果目录：{output.resolve()}")


if __name__ == "__main__":
    main()
