# 图像特征点检测与匹配

数字图像处理课程大作业：比较图像特征检测与匹配方法，利用 RANSAC 剔除错误匹配，并实现图像配准与可视化展示。

## 文档

- [答辩纲要](答辩纲要.md)：第一~四部分的 5 分钟答辩要点。
- [实验报告](实验报告.md)：记录说明 + 全部实验报告（001、2.1–2.5、3.1–3.4、4.1–4.4）。
- [AI 使用记录](AI使用记录.md)：AI 参与、现成接口、待学习内容和 Streamlit 速查。

## 环境准备

使用 Python 3.12 创建虚拟环境并安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

已验证导入 Python 3.12.2、OpenCV 5.0.0、Streamlit 1.67.0、NumPy 2.5.5 和 Matplotlib 3.11.2。

## 运行 Demo

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\app.py
```

浏览器打开 `http://127.0.0.1:8501`。修改 `src/ui_analysis.py` 或 `src/ui_utils.py` 后要重启服务，避免缓存旧模块。

## 算法脚本

`src/` 下按实验拆分：`preprocess.py`、`detect_orb.py`、`match_orb.py`、`match_sift.py`、`compare_methods.py`、`ransac_filter.py`、`align_images.py`、`compare_scenarios.py`、`failure_analysis.py`、`real_photos.py`、`ui_utils.py`、`ui_analysis.py`、`app.py`、`app_test.py`。每个实验的运行命令见实验报告对应章节。

实拍图在 `examples/real/`，真实场景测试的结果在 `results/5.1/`。

数据集应按原始来源的许可获取；不默认将完整数据集上传至仓库。
