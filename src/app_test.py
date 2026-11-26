"""用 Streamlit AppTest 做界面回归测试。"""
import os
import sys
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess import read_image
from ui_analysis import detect_and_match


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    app = root / "src" / "app.py"

    at = AppTest.from_file(str(app))
    at.run()
    assert not at.exception, at.exception
    assert len(at.file_uploader) == 2
    print("PASS: 初始页面")

    at.button[0].click().run()
    assert not at.exception, at.exception
    joined = "\n".join(c.value for c in at.caption)
    assert "左图：324 个特征点" in joined, joined
    assert "右图：318 个特征点" in joined, joined
    assert "内点 232" in joined and "97.9%" in joined, joined
    print("PASS: ORB 检测/匹配/RANSAC")

    at.radio[0].set_value("SIFT").run()
    joined = "\n".join(c.value for c in at.caption)
    assert "左图：177 个特征点" in joined, joined
    assert "右图：176 个特征点" in joined, joined
    assert "内点 149" in joined and "100.0%" in joined, joined
    print("PASS: SIFT 检测/匹配/RANSAC")

    at.radio[0].set_value("ORB").run()
    at.slider[2].set_value(1).run()
    joined = "\n".join(c.value for c in at.caption)
    assert "内点 196" in joined and "82.7%" in joined, joined
    print("PASS: 阈值 1 的 ORB 结果")

    left = read_image(root / "examples" / "sample_left.png")
    flat = np.full((360, 520, 3), (40, 40, 40), dtype=np.uint8)
    base = detect_and_match(left, flat, "ORB", 500)
    assert base["error"] is not None
    print("PASS: 纯色图提示")

    print("ALL PASS")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"FAIL: {error}")
        sys.stdout.flush()
        os._exit(1)
