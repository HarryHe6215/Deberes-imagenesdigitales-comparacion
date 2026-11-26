# 图像特征点检测与匹配

数字图像处理课程大作业：用 ORB/SIFT 检测两张有重叠区域的图片，匹配特征点，用 RANSAC 剔除错误匹配、估计单应矩阵，完成图像配准和拼接，并提供一个可上传、可预览、可下载结果的 Streamlit 网页 Demo。

## 项目内容

- 特征点检测：ORB、SIFT；
- 特征匹配：汉明距离 / 欧氏距离 + 双向一致检查；
- 几何筛选：RANSAC + 单应矩阵，输出内点/外点；
- 图像配准：warp 对齐、50/50 叠加、平均绝对差；
- 图像拼接：按变换后的包围盒建画布，重叠区融合；
- 交互 Demo：上传、示例图、方法和参数切换、5 个标签页、结果下载、质量提示；
- 真实场景：两组生活实拍图（creature、bridge）的测试结果。

## 实验网页地址

本地启动后访问：

```text
http://127.0.0.1:8501
```

启动命令：

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\app.py
```

修改 `src/ui_analysis.py` 或 `src/ui_utils.py` 后要重启服务，避免缓存旧模块。

## 操作方式

1. 打开网页，左侧上传两张有重叠区域的图片，或点“加载示例图”；
2. 选 ORB/SIFT，调特征点上限、显示匹配数、RANSAC 阈值；
3. 在右侧标签页查看特征点、初始匹配、RANSAC 筛选、配准、拼接；
4. 每个标签页可以下载结果图。

## 文档

- [答辩纲要](答辩纲要.md)：全过程的答辩结果与 5 分钟答辩要点。
- [实验报告](实验报告.md)：记录说明 + 全部实验报告（含真实场景测试）。
- [AI 使用记录](AI使用记录.md)：AI 参与、现成接口、待学习内容和 Streamlit 速查。

## 图片与素材

所有图片集中在 `assets/`：

- `assets/requirements/`：课程要求课件截图；
- `assets/experiments/`：实验示例图和结果图；
- `assets/life/`：生活实拍图（creature、bridge）。

## 环境准备

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

已验证 Python 3.12.2、OpenCV 5.0.0、Streamlit 1.67.0、NumPy 2.5.5、Matplotlib 3.11.2。

## 算法脚本

`src/` 下按实验拆分：`preprocess.py`、`detect_orb.py`、`match_orb.py`、`match_sift.py`、`compare_methods.py`、`ransac_filter.py`、`align_images.py`、`compare_scenarios.py`、`failure_analysis.py`、`real_photos.py`、`ui_utils.py`、`ui_analysis.py`、`app.py`、`app_test.py`。

## 仓库

https://github.com/HarryHe6215/Deberes-imagenesdigitales-comparacion
