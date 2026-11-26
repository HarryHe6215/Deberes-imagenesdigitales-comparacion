"""在同一对图片上比较 ORB 与 SIFT 的检测和匹配。"""
import argparse
import statistics
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def run_method(name, create_detector, norm_type, images, grays, repeats):
    """用指定方法检测两张图并做双向一致匹配。"""
    detector = create_detector()
    # 预热：第一次调用可能包含初始化，不计入计时。
    detector.detectAndCompute(grays[0], None)
    detector.detectAndCompute(grays[1], None)

    def detect():
        return [detector.detectAndCompute(gray, None) for gray in grays]

    features, detect_ms = timed(detect, repeats)
    (keypoints1, descriptors1), (keypoints2, descriptors2) = features
    if descriptors1 is None or descriptors2 is None:
        return {
            "name": name,
            "keypoints": (len(keypoints1), len(keypoints2)),
            "matches": None,
            "detect_ms": detect_ms,
            "match_ms": None,
            "keypoints1": keypoints1,
            "keypoints2": keypoints2,
            "all_matches": None,
        }

    matcher = cv2.BFMatcher(norm_type, crossCheck=True)
    matcher.match(descriptors1, descriptors2)  # 预热
    matches, match_ms = timed(
        lambda: sorted(matcher.match(descriptors1, descriptors2), key=lambda m: m.distance),
        repeats,
    )
    return {
        "name": name,
        "keypoints": (len(keypoints1), len(keypoints2)),
        "matches": len(matches),
        "detect_ms": detect_ms,
        "match_ms": match_ms,
        "keypoints1": keypoints1,
        "keypoints2": keypoints2,
        "all_matches": matches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="比较 ORB 与 SIFT 的检测和匹配")
    parser.add_argument("image1", type=Path)
    parser.add_argument("image2", type=Path)
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--show", type=int, default=50, help="每种方法展示的匹配数")
    parser.add_argument("--repeats", type=int, default=5, help="计时重复次数")
    parser.add_argument("--output", type=Path, default=Path("results/2.5"))
    args = parser.parse_args()
    if args.max_features <= 0 or args.show <= 0 or args.repeats < 1:
        parser.error("参数都需要大于 0")

    images = [read_image(args.image1), read_image(args.image2)]
    grays = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in images]
    args.output.mkdir(parents=True, exist_ok=True)

    results = [
        run_method("ORB", lambda: cv2.ORB_create(nfeatures=args.max_features),
                   cv2.NORM_HAMMING, images, grays, args.repeats),
        run_method("SIFT", lambda: cv2.SIFT_create(nfeatures=args.max_features),
                   cv2.NORM_L2, images, grays, args.repeats),
    ]

    for result in results:
        if result["all_matches"] is None:
            print(f"{result['name']}：至少一张图没有检测到特征点，跳过匹配。")
            continue
        shown = result["all_matches"][:args.show]
        result_img = cv2.drawMatches(images[0], result["keypoints1"], images[1], result["keypoints2"],
                                     shown, None,
                                     flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        save_image(args.output / f"{result['name'].lower()}_matches.png", result_img)

    lines = [
        f"# {args.image1.name} vs {args.image2.name}",
        "",
        "| 方法 | 特征点（图1/图2） | 匹配对数 | 检测耗时(ms) | 匹配耗时(ms) |",
        "|---|---|---:|---:|---:|",
    ]
    for result in results:
        kp1, kp2 = result["keypoints"]
        match_text = "无" if result["matches"] is None else result["matches"]
        match_time = "—" if result["match_ms"] is None else f"{result['match_ms']:.2f}"
        lines.append(f"| {result['name']} | {kp1}/{kp2} | {match_text} | {result['detect_ms']:.2f} | {match_time} |")
    lines.append("")
    lines.append(f"计时为 {args.repeats} 次重复的中位数。")
    (args.output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    labels = [r["name"] for r in results]
    colors = ["tab:blue", "tab:orange"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].bar(labels, [r["keypoints"][0] + r["keypoints"][1] for r in results], color=colors)
    axes[0].set_title("Keypoints (both images)")
    axes[1].bar(labels, [r["matches"] if r["matches"] is not None else 0 for r in results], color=colors)
    axes[1].set_title("Cross-check matches")
    axes[2].bar(labels, [r["detect_ms"] for r in results], color=colors)
    axes[2].set_title("Detection time (ms, median)")
    for axis in axes:
        axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output / "comparison_chart.png", dpi=150)
    plt.close(fig)
    print(f"结果目录：{args.output.resolve()}")


if __name__ == "__main__":
    main()
