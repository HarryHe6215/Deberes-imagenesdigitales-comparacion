"""界面用的检测、匹配、RANSAC 和拼接函数。"""
import cv2
import numpy as np


def detect_and_match(left, right, method="ORB", max_features=500):
    """检测特征点并做双向一致匹配，返回原始结果。"""
    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    if method == "SIFT":
        detector = cv2.SIFT_create(nfeatures=max_features)
        norm_type = cv2.NORM_L2
    else:
        detector = cv2.ORB_create(nfeatures=max_features)
        norm_type = cv2.NORM_HAMMING

    kp_left, des_left = detector.detectAndCompute(gray_left, None)
    kp_right, des_right = detector.detectAndCompute(gray_right, None)
    base = {
        "method": method,
        "norm_type": norm_type,
        "kp_left": kp_left,
        "kp_right": kp_right,
        "des_left": des_left,
        "des_right": des_right,
        "matches": [],
        "keypoints_left": len(kp_left),
        "keypoints_right": len(kp_right),
        "error": None,
    }
    if des_left is None or des_right is None:
        base["error"] = "至少一张图没有检测到可用特征点，请换纹理更丰富的图片。"
        return base
    matcher = cv2.BFMatcher(norm_type, crossCheck=True)
    base["matches"] = sorted(matcher.match(des_left, des_right), key=lambda m: m.distance)
    if not base["matches"]:
        base["error"] = "没有找到匹配点，请换有重叠区域的图片。"
    return base


def analyze_pair(left, right, method="ORB", max_features=500, show=50):
    """4.2 用的检测/匹配展示。"""
    base = detect_and_match(left, right, method, max_features)
    result = {
        "method": method,
        "keypoints_left": base["keypoints_left"],
        "keypoints_right": base["keypoints_right"],
        "matches": len(base["matches"]),
        "shown": 0,
        "distance_min": None,
        "distance_max": None,
        "keypoints_image_left": cv2.drawKeypoints(left, base["kp_left"], None, color=(0, 0, 255)),
        "keypoints_image_right": cv2.drawKeypoints(right, base["kp_right"], None, color=(0, 0, 255)),
        "matches_image": None,
        "base": base,
        "error": base["error"],
    }
    if result["error"] is not None:
        return result
    shown = base["matches"][:show]
    result["shown"] = len(shown)
    result["distance_min"] = shown[0].distance
    result["distance_max"] = shown[-1].distance
    result["matches_image"] = cv2.drawMatches(
        left, base["kp_left"], right, base["kp_right"], shown, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return result


def _draw_colored_matches(left, right, kp_left, kp_right, matches, mask, show):
    """内点绿线、外点红线。"""
    height1, width1 = left.shape[:2]
    height2, width2 = right.shape[:2]
    canvas = np.zeros((max(height1, height2), width1 + width2, 3), dtype=np.uint8)
    canvas[:height1, :width1] = left
    canvas[:height2, width1:] = right
    for match, is_inlier in zip(matches[:show], mask[:show]):
        point1 = tuple(np.round(kp_left[match.queryIdx].pt).astype(int))
        point2 = tuple((np.round(kp_right[match.trainIdx].pt) + [width1, 0]).astype(int))
        color = (0, 200, 0) if is_inlier else (0, 0, 255)
        cv2.line(canvas, point1, point2, color, 1, cv2.LINE_AA)
    return canvas


def stitch_pair(left, right, homography):
    """把两张图放到同一画布上，重叠区各取一半。"""
    height1, width1 = left.shape[:2]
    height2, width2 = right.shape[:2]
    homography_inv = np.linalg.inv(homography)

    corners_left = np.float32([[0, 0], [width1, 0], [width1, height1], [0, height1]])
    corners_right = np.float32([[0, 0], [width2, 0], [width2, height2], [0, height2]])
    warped_corners = cv2.perspectiveTransform(
        corners_right.reshape(-1, 1, 2), homography_inv
    ).reshape(-1, 2)
    all_corners = np.vstack([corners_left, warped_corners])
    min_x, min_y = all_corners.min(axis=0)
    max_x, max_y = all_corners.max(axis=0)
    canvas_w = int(round(max_x - min_x))
    canvas_h = int(round(max_y - min_y))
    if canvas_w <= 0 or canvas_h <= 0 or canvas_w * canvas_h > 12_000_000:
        return None

    translation = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float64)
    warped_left = cv2.warpPerspective(left, translation, (canvas_w, canvas_h))
    warped_right = cv2.warpPerspective(right, translation @ homography_inv, (canvas_w, canvas_h))
    mask_left = cv2.warpPerspective(
        np.full((height1, width1), 255, np.uint8), translation, (canvas_w, canvas_h)
    ) > 0
    mask_right = cv2.warpPerspective(
        np.full((height2, width2), 255, np.uint8), translation @ homography_inv, (canvas_w, canvas_h)
    ) > 0

    panorama = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    only_left = mask_left & ~mask_right
    only_right = mask_right & ~mask_left
    both = mask_left & mask_right
    panorama[only_left] = warped_left[only_left]
    panorama[only_right] = warped_right[only_right]
    if both.any():
        panorama[both] = cv2.addWeighted(warped_left, 0.5, warped_right, 0.5, 0)[both]
    return panorama


def filter_and_align(left, right, method="ORB", max_features=500, threshold=5.0, show=50, base=None):
    """4.3 用的 RANSAC 筛选、配准和拼接。"""
    if base is None:
        base = detect_and_match(left, right, method, max_features)
    result = {
        "method": method,
        "keypoints_left": base["keypoints_left"],
        "keypoints_right": base["keypoints_right"],
        "matches": len(base["matches"]),
        "inliers": 0,
        "outliers": 0,
        "ratio": 0.0,
        "homography": None,
        "filtered_image": None,
        "warped_image": None,
        "overlay_image": None,
        "panorama_image": None,
        "mean_diff": None,
        "error": base["error"],
    }
    if result["error"] is not None:
        return result
    matches = base["matches"]
    if len(matches) < 4:
        result["error"] = "匹配少于 4 对，无法估计单应矩阵。"
        return result

    kp_left, kp_right = base["kp_left"], base["kp_right"]
    src = np.float32([kp_left[m.queryIdx].pt for m in matches])
    dst = np.float32([kp_right[m.trainIdx].pt for m in matches])
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
    if homography is None or mask is None:
        result["error"] = "RANSAC 没有找到可用的单应矩阵。"
        return result
    mask = mask.ravel().astype(bool)
    inliers = int(mask.sum())
    result["inliers"] = inliers
    result["outliers"] = len(matches) - inliers
    result["ratio"] = inliers / len(matches)
    result["homography"] = homography

    result["filtered_image"] = _draw_colored_matches(
        left, right, kp_left, kp_right, matches, mask, show
    )

    height1, width1 = left.shape[:2]
    homography_inv = np.linalg.inv(homography)
    warped = cv2.warpPerspective(right, homography_inv, (width1, height1))
    valid = cv2.warpPerspective(
        np.full(right.shape[:2], 255, np.uint8), homography_inv, (width1, height1)
    )
    overlap = valid > 0
    if overlap.any():
        gray_diff = cv2.cvtColor(cv2.absdiff(left, warped), cv2.COLOR_BGR2GRAY)
        result["mean_diff"] = float(gray_diff[overlap].mean())
    result["warped_image"] = warped
    result["overlay_image"] = cv2.addWeighted(left, 0.5, warped, 0.5, 0)
    result["panorama_image"] = stitch_pair(left, right, homography)
    return result
