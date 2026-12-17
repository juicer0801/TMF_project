import streamlit as st
import requests
import time

# 设置标题
st.title('新闻分类预测')
st.write('这是一个投满分分类项目:')

# 2. 获取用户输入的文本
text = st.text_input('请输入要查询分类的文本: ')

# 发送请求给后端
url = 'http://127.0.0.1:6666/predict'
if st.button('基于随机森林模型获取分类'):
    start_time = time.time()
    try:
        response = requests.post(url, json={'text': text})
        end_time = time.time()
        st.write(f'预测结果为: {response.json()["pred_class"]}')
        st.write(f'预测耗时为: {((end_time - start_time)*1000):.2f}毫秒')
    except Exception as e:
        st.write(f'出问题了: {e}')
