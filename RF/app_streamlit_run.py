# 该脚本用于: 启动streamlit网页的.

import subprocess
import sys
from pathlib import Path

app_file = Path(r"D:\python_project\NLP\投满分项目\RF\app_streamlit.py")
print("Python 解释器：", sys.executable)
print("目标文件是否存在：", app_file.exists())

subprocess.run([
    sys.executable,
    "-m",
    "streamlit",
    "run",
    str(app_file)
])


