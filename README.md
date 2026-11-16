# 图像特征点检测与匹配

数字图像处理课程大作业：比较图像特征检测与匹配方法，利用 RANSAC 剔除错误匹配，并实现图像配准与可视化展示。

当前已完成基础环境配置，算法和界面尚未完成。开发与实验过程见 [实验记录](experiments/README.md)。

## 环境准备

使用 Python 3.12 创建虚拟环境并安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

已验证导入 Python 3.12.2、OpenCV 5.0.0、Streamlit 1.67.0、NumPy 2.5.5 和 Matplotlib 3.11.2；实际算法兼容性尚待测试。程序运行步骤将在实现后补充。

数据集应按原始来源的许可获取；不默认将完整数据集上传至仓库。
