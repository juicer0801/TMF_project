              # 该脚本用于: 启动streamlit网页的.

import subprocess
import sys
from pathlib import Path

app_file = Path(__file__).resolve().parent / "app_streamlit.py"

subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_file)])
