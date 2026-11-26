"""图像特征点检测与匹配的 Streamlit 界面（4.4：提示、下载与测试）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from preprocess import read_image
from ui_analysis import analyze_pair, filter_and_align
from ui_utils import decode_upload, encode_png

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="图像特征点检测与匹配", page_icon="🔍", layout="wide")

st.title("图像特征点检测与匹配")
st.caption("数字图像处理课程大作业 · 交互 Demo")

with st.sidebar:
    st.header("输入图片")
    left_file = st.file_uploader("左图", type=["png", "jpg", "jpeg", "bmp"])
    right_file = st.file_uploader("右图", type=["png", "jpg", "jpeg", "bmp"])
    use_sample = st.session_state.get("use_sample", False)
    if st.button("加载示例图" if not use_sample else "清除示例图"):
        st.session_state["use_sample"] = not use_sample
        use_sample = not use_sample
    st.caption("建议上传两张有重叠区域的图片。")

    st.divider()
    st.header("检测与配准")
    method = st.radio("方法", ["ORB", "SIFT"], horizontal=True)
    max_features = st.slider("特征点上限", 100, 1000, 500, step=100)
    show = st.slider("显示匹配数", 10, 100, 50, step=10)
    ransac_threshold = st.slider("RANSAC 阈值（像素）", 1, 20, 5, step=1)

    with st.expander("使用说明"):
        st.markdown(
            "1. 上传两张有重叠区域的图片，或点“加载示例图”；\n"
            "2. 选 ORB/SIFT，调特征点上限、显示匹配数、RANSAC 阈值；\n"
            "3. 在右侧标签页看特征点、初始匹配、RANSAC、配准和拼接；\n"
            "4. 每个标签页都可以下载结果图。"
        )
    with st.expander("参数说明"):
        st.markdown(
            "- 方法：ORB 快、点密；SIFT 慢、更稳。\n"
            "- 特征点上限：希望保留的最多特征点数。\n"
            "- 显示匹配数：图上画多少条线，只影响显示。\n"
            "- RANSAC 阈值：重投影误差小于它的匹配算内点。"
        )

if use_sample:
    left = read_image(ROOT / "examples" / "sample_left.png")
    right = read_image(ROOT / "examples" / "sample_right.png")
    left_name, right_name = "sample_left.png", "sample_right.png"
else:
    left = decode_upload(left_file)
    right = decode_upload(right_file)
    left_name = left_file.name if left_file is not None else ""
    right_name = right_file.name if right_file is not None else ""

if not use_sample:
    if left_file is not None and left is None:
        st.error("左图解码失败，请换一张图片。")
    if right_file is not None and right is None:
        st.error("右图解码失败，请换一张图片。")

if left is None or right is None:
    st.info("请在左侧上传两张图片，或点击“加载示例图”。界面会在这里显示预览。")
else:
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("左图")
        st.image(left, channels="BGR", width="stretch")
        st.caption(f"{left_name} · {left.shape[1]}×{left.shape[0]} · {left.shape[2]} 通道")
    with col_right:
        st.subheader("右图")
        st.image(right, channels="BGR", width="stretch")
        st.caption(f"{right_name} · {right.shape[1]}×{right.shape[0]} · {right.shape[2]} 通道")

    with st.spinner("正在检测、匹配和配准..."):
        analysis = analyze_pair(left, right, method, max_features, show)
        aligned = filter_and_align(left, right, method, max_features, ransac_threshold, show,
                                   base=analysis["base"])

    if analysis["error"] is not None:
        st.warning(analysis["error"])
    else:
        quality = []
        if aligned["error"] is None:
            if aligned["ratio"] < 0.3:
                quality.append(f"内点比例只有 {aligned['ratio']:.1%}，单应矩阵可能不可靠。")
            if aligned["mean_diff"] is not None and aligned["mean_diff"] > 20:
                quality.append(f"重叠区平均绝对差 {aligned['mean_diff']:.1f}，对齐偏差较大。")
            if aligned["panorama_image"] is None:
                quality.append("拼接画布过大，可能是 H 估偏。")
        for message in quality:
            st.warning(message)

        tab_kp, tab_match, tab_ransac, tab_align, tab_stitch = st.tabs(
            ["特征点", "初始匹配", "RANSAC 筛选", "配准", "拼接"]
        )

        with tab_kp:
            kp_left_col, kp_right_col = st.columns(2)
            with kp_left_col:
                st.image(analysis["keypoints_image_left"], channels="BGR", width="stretch")
                st.caption(f"左图：{analysis['keypoints_left']} 个特征点")
                st.download_button("下载左图特征点", encode_png(analysis["keypoints_image_left"]),
                                   "keypoints_left.png", "image/png")
            with kp_right_col:
                st.image(analysis["keypoints_image_right"], channels="BGR", width="stretch")
                st.caption(f"右图：{analysis['keypoints_right']} 个特征点")
                st.download_button("下载右图特征点", encode_png(analysis["keypoints_image_right"]),
                                   "keypoints_right.png", "image/png")

        with tab_match:
            fmt = "{:.2f}" if analysis["method"] == "SIFT" else "{:.0f}"
            st.image(analysis["matches_image"], channels="BGR", width="stretch")
            st.caption(
                f"匹配 {analysis['matches']} 对，图中展示 {analysis['shown']} 对，"
                f"距离 {fmt.format(analysis['distance_min'])}–{fmt.format(analysis['distance_max'])}"
            )
            st.download_button("下载初始匹配图", encode_png(analysis["matches_image"]),
                               "matches.png", "image/png")

        with tab_ransac:
            if aligned["error"] is not None:
                st.warning(aligned["error"])
            else:
                st.image(aligned["filtered_image"], channels="BGR", width="stretch")
                st.caption(
                    f"匹配 {aligned['matches']} 对，内点 {aligned['inliers']}、外点 {aligned['outliers']}，"
                    f"内点比例 {aligned['ratio']:.1%}"
                )
                st.download_button("下载 RANSAC 筛选图", encode_png(aligned["filtered_image"]),
                                   "ransac.png", "image/png")

        with tab_align:
            if aligned["error"] is not None:
                st.warning(aligned["error"])
            else:
                align_left, align_right = st.columns(2)
                with align_left:
                    st.image(aligned["warped_image"], channels="BGR", width="stretch")
                    st.caption("右图变换到左图视角")
                    st.download_button("下载变换后的右图", encode_png(aligned["warped_image"]),
                                       "warped_right.png", "image/png")
                with align_right:
                    st.image(aligned["overlay_image"], channels="BGR", width="stretch")
                    st.caption("左图与变换后右图 50/50 混合")
                    st.download_button("下载 50/50 混合图", encode_png(aligned["overlay_image"]),
                                       "overlay.png", "image/png")
                if aligned["mean_diff"] is not None:
                    st.caption(f"重叠区平均绝对差：{aligned['mean_diff']:.2f}")
                else:
                    st.caption("没有有效重叠区域")

        with tab_stitch:
            if aligned["error"] is not None:
                st.warning(aligned["error"])
            elif aligned["panorama_image"] is None:
                st.warning("拼接画布过大，可能是 H 估偏；换一组图或调阈值再试。")
            else:
                st.image(aligned["panorama_image"], channels="BGR", width="stretch")
                st.caption(
                    f"拼接结果：{aligned['panorama_image'].shape[1]}×{aligned['panorama_image'].shape[0]}"
                )
                st.download_button("下载拼接图", encode_png(aligned["panorama_image"]),
                                   "panorama.png", "image/png")

st.divider()
st.markdown(
    "**第四部分完成：上传、检测、匹配、RANSAC、配准、拼接和结果下载。** "
    "下一步是第五部分的报告、视频和答辩。"
)
