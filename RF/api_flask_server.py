"""
该脚本用于实现: flask的服务端, 理解为: 服务器即可, 该脚本必须先启动, 其它的flask服务才能成功访问.
大白话: 通过flask组件, 构建 路由 + 视图函数(这里是: 预测函数)的服务.
"""

# 导包
from flask import Flask, request, jsonify
from rf_predict_fn import predict          # 我们自己写的: 随机森林版的 预测函数.

# 创建flask对象
app = Flask(__name__)

# 定义路由和视图函数
@app.route('/predict', methods=['POST'])
def predict_fn():
    """预测函数"""
    print("预测函数被调用了")
    # 获取请求参数
    data = request.get_json()             # 获取请求参数, 返回的是json格式的数据
    # 调用预测函数
    result = predict(data)
    # 返回结果
    return jsonify(result)                # 例如: {'text': '体验2D巅峰 倚天屠龙记十大创新概览', 'pred_class': 'game'}

# 启动App应用.
if __name__ == '__main__':
    # 参1: ip地址, 参2:端口号, 参3: debug模式(调试模式, 代码修改后, 自动重启服务, 适合开发阶段, 生产环境需关闭)
    app.run(host='0.0.0.0', port=6666, debug=True)

