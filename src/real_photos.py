"""在两组实拍图上跑检测、匹配、RANSAC、配准和拼接。"""
import argparse
from pathlib import Path

import cv2

from preprocess import read_image, save_image
from ui_analysis import analyze_pair, filter_and_align

PAIRS = [
    ("creature", "examples/real/creature_full.jpg", "examples/real/creature_face.jpg"),
    ("bridge", "examples/real/bridge_night_1.jpg", "examples/real/bridge_night_2.jpg"),
]


def resize_for_doc(image, max_width=1400):
    """结果图缩到适合文档的宽度，统计数字不受影响。"""
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / width
    return cv2.resize(image, (max_width, int(round(height * scale))), interpolation=cv2.INTER_AREA)


def main() -> None:
    parser = argparse.ArgumentParser(description="真实场景测试")
    parser.add_argument("--max-features", type=int, default=1000)
    parser.add_argument("--threshold", type=float, default=5.0)
    parser.add_argument("--show", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("results/5.1"))
    args = parser.parse_args()

    rows = []
    for name, left_path, right_path in PAIRS:
        left = read_image(Path(left_path))
        right = read_image(Path(right_path))
        for method in ("ORB", "SIFT"):
            analysis = analyze_pair(left, right, method, args.max_features, args.show)
            row = {
                "pair": name,
                "method": method,
                "keypoints": (analysis["keypoints_left"], analysis["keypoints_right"]),
                "matches": analysis["matches"],
                "inliers": 0,
                "ratio": 0.0,
                "mean_diff": None,
                "panorama": None,
                "error": analysis["error"],
            }
            if analysis["error"] is None:
                aligned = filter_and_align(
                    left, right, method, args.max_features, args.threshold, args.show,
                    base=analysis["base"],
                )
                row["inliers"] = aligned["inliers"]
                row["ratio"] = aligned["ratio"]
                row["mean_diff"] = aligned["mean_diff"]
                row["error"] = aligned["error"]
                out_dir = args.output / name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_image(out_dir / f"{method.lower()}_matches.png",
                           resize_for_doc(analysis["matches_image"]))
                if aligned["error"] is None:
                    save_image(out_dir / f"{method.lower()}_ransac.png",
                               resize_for_doc(aligned["filtered_image"]))
                    if aligned["panorama_image"] is not None:
                        save_image(out_dir / f"{method.lower()}_panorama.png",
                                   resize_for_doc(aligned["panorama_image"]))
                        row["panorama"] = aligned["panorama_image"].shape
            rows.append(row)

    lines = [
        "# 真实场景测试",
        "",
        f"特征点上限 {args.max_features}，RANSAC 阈值 {args.threshold} 像素。",
        "",
        "| 组 | 方法 | 特征点（左/右） | 匹配 | 内点 | 内点比例 | 对齐差异 | 拼接尺寸 | 状态 |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        kp1, kp2 = row["keypoints"]
        diff = "—" if row["mean_diff"] is None else f"{row['mean_diff']:.2f}"
        pano = "—" if row["panorama"] is None else f"{row['panorama'][1]}×{row['panorama'][0]}"
        status = "成功" if row["error"] is None else row["error"]
        lines.append(
            f"| {row['pair']} | {row['method']} | {kp1}/{kp2} | {row['matches']} | "
            f"{row['inliers']} | {row['ratio']:.1%} | {diff} | {pano} | {status} |"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
