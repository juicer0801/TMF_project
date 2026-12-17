# 该脚本: 封装的是给用户使用的前端页面.

import streamlit as st
import requests
import time
from config import Config

conf = Config()
url = f'http://127.0.0.1:{conf.flask_port}/predict'     # 与服务端端口保持一致, 从配置读取

# 设置标题.
st.title('投满分分类项目')
st.write('这是一个投满分分类项目')

# 获取用户输入的文本
text = st.text_input('请输入要查询分类的文本: ')

# 后台发送请求.
if st.button('基于 FastText 模型获取分类'):
    if not text.strip():
        st.warning('请先输入文本!')
    else:
        start_time = time.time()
        try:
            r = requests.post(url, json={'text': text}, timeout=10)
            r.raise_for_status()                        # 非2xx状态码直接抛异常, 走到 except
            total_time = (time.time() - start_time) * 1000
            st.write(f'耗时: {total_time:.2f} ms')
            st.write(f'预测结果: {r.json()["pred_class"]}')
        except requests.exceptions.ConnectionError:
            st.error('无法连接预测服务, 请先启动 api_flask_server.py!')
        except Exception as e:
            st.error(f'出问题了, 请与管理员联系: {e}')
