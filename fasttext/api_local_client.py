# 该脚本的作用是: 文字版的客户端, 向 FastText 预测服务发送请求并展示结果.

import requests

# 定义地址接口
url = 'http://127.0.0.1:8888/predict'

try:
    # 接收用户录入的: 新闻标题.
    text = input('请录入新闻标题: ')
    # 发送请求, 并接收结果(FastText模型的预测结果)
    r = requests.post(url, json={'text': text}, timeout=10)
    r.raise_for_status()
    # 打印结果.
    print(f'预测结果为: {r.json()}')

except requests.exceptions.ConnectionError:
    print('无法连接预测服务, 请先启动 api_flask_server.py!')
except Exception as e:
    print(f'出问题了: {e}')
