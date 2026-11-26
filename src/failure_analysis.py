"""分析模糊、纯色和低重叠三种失败场景。"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preprocess import read_image
from compare_scenarios import run_scenario, save_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="分析失败场景")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=Path("results/3.4"))
    args = parser.parse_args()
    if args.max_features <= 0 or args.threshold <= 0:
        parser.error("--max-features 和 --threshold 都需要大于 0")

    left = read_image(args.left)
    right = read_image(args.right)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    methods = [
        ("ORB", cv2.ORB_create(nfeatures=args.max_features), cv2.NORM_HAMMING),
        ("SIFT", cv2.SIFT_create(nfeatures=args.max_features), cv2.NORM_L2),
    ]

    kernels = [1, 3, 5, 7, 11, 15, 21]
    sweep_rows = []
    for kernel in kernels:
        if kernel == 1:
            variant = right.copy()
        else:
            variant = cv2.GaussianBlur(right, (kernel, kernel), kernel / 3)
        mask = np.full(variant.shape[:2], 255, dtype=np.uint8)
        for method_name, detector, norm in methods:
            result = run_scenario(left, variant, mask, detector, norm, args.threshold,
                                  keep_images=(kernel == kernels[-1]))
            sweep_rows.append({"kernel": kernel, "method": method_name, "result": result})
            if result.get("mean_diff") is not None and kernel == kernels[-1]:
                save_comparison(result, output, f"blur{kernel}_{method_name.lower()}_comparison")

    lines = [
        "# 模糊程度扫描",
        "",
        f"RANSAC 阈值：{args.threshold} 像素；高斯核 sigma = kernel / 3。",
        "",
        "| 核大小 | 方法 | 特征点（图1/图2） | 匹配 | 内点 | 内点比例 | 对齐平均绝对差 | 状态 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in sweep_rows:
        result = row["result"]
        kp1, kp2 = result["keypoints"]
        diff = "—" if result["mean_diff"] is None else f"{result['mean_diff']:.2f}"
        lines.append(
            f"| {row['kernel']} | {row['method']} | {kp1}/{kp2} | {result['matches']} | "
            f"{result['inliers']} | {result['ratio']:.1%} | {diff} | {result['status']} |"
        )
    (output / "blur_sweep.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # 失败场景：纯色图、低重叠
    flat = np.full((right.shape[0], right.shape[1], 3), (40, 40, 40), dtype=np.uint8)
    flat_mask = np.full(flat.shape[:2], 255, dtype=np.uint8)
    low_overlap = right[:, 240:]
    low_mask = np.full(low_overlap.shape[:2], 255, dtype=np.uint8)
    cases = [("纯色图", flat, flat_mask), ("低重叠", low_overlap, low_mask)]

    failure_rows = []
    for case_name, image, mask in cases:
        for method_name, detector, norm in methods:
            result = run_scenario(left, image, mask, detector, norm, args.threshold,
                                  keep_images=(case_name == "低重叠"))
            failure_rows.append({"case": case_name, "method": method_name, "result": result})
            if result.get("mean_diff") is not None:
                save_comparison(result, output, f"{case_name}_{method_name.lower()}_comparison")

    lines = [
        "# 失败场景",
        "",
        f"RANSAC 阈值：{args.threshold} 像素。",
        "",
        "| 场景 | 方法 | 特征点（图1/图2） | 匹配 | 内点 | 内点比例 | 对齐平均绝对差 | 状态 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in failure_rows:
        result = row["result"]
        kp1, kp2 = result["keypoints"]
        diff = "—" if result["mean_diff"] is None else f"{result['mean_diff']:.2f}"
        lines.append(
            f"| {row['case']} | {row['method']} | {kp1}/{kp2} | {result['matches']} | "
            f"{result['inliers']} | {result['ratio']:.1%} | {diff} | {result['status']} |"
        )
    (output / "failures.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for method_name in ("ORB", "SIFT"):
        ratios = [next(r["result"]["ratio"] for r in sweep_rows
                       if r["kernel"] == k and r["method"] == method_name) for k in kernels]
        diffs = [next(r["result"]["mean_diff"] for r in sweep_rows
                      if r["kernel"] == k and r["method"] == method_name) for k in kernels]
        axes[0].plot(kernels, ratios, marker="o", label=method_name)
        axes[1].plot(kernels, [np.nan if d is None else d for d in diffs], marker="o", label=method_name)
    axes[0].set_title("Inlier ratio vs blur kernel")
    axes[0].set_xlabel("Gaussian kernel size")
    axes[0].set_ylabel("Inlier ratio")
    axes[1].set_title("Mean abs diff vs blur kernel")
    axes[1].set_xlabel("Gaussian kernel size")
    axes[1].set_ylabel("Mean abs diff (gray levels)")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "blur_sweep_chart.png", dpi=150)
    plt.close(fig)

    print(f"结果目录：{output.resolve()}")


if __name__ == "__main__":
    main()
