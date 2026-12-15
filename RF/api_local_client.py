# 该脚本的作用是: 创建1个Flask应用, 并且启动应用(可以理解为: 文字版的客户端)

# 导包
import requests

# 定义地址接口
url = 'http://127.0.0.1:6666/predict'

# 2. 测试接口调用.
try:
    # 3. 先接收用户录入的: 新闻标题.
    text = input('请录入新闻标题: ')
    # 4. 发送请求(给url地址), 并接收结果(随机森林模型的预测结果)
    r = requests.post(url, json={'text': text})
    # 5. 打印结果.
    print(f'预测结果为: {r.json()}')

except Exception as e:
    print(f'出问题了: {e}')