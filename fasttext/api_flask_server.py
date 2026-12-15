"""
该脚本用于实现: flask的服务端, 该脚本必须先启动, 其它客户端才能成功访问.
大白话: 通过flask组件, 构建 路由 + 视图函数(这里是: 预测函数)的服务.
"""

# 导包
from flask import Flask, request, jsonify
from config import Config
from ft_predict_fun import predict_fn          # 我们自己写的: fastText版的 预测函数.

conf = Config()

# 创建flask对象
app = Flask(__name__)

# 定义路由和视图函数
@app.route('/predict', methods=['POST'])
def predict_view():
    """预测接口的视图函数(注意: 不能与导入的 predict_fn 同名, 否则会递归调用)"""
    # 1. 获取请求参数, 并做基本校验
    data = request.get_json(silent=True)       # silent=True: 解析失败返回 None 而不是直接报错
    if not isinstance(data, dict) or not data.get('text', '').strip():
        return jsonify({'error': "请求体必须是 JSON 且包含非空的 'text' 字段"}), 400

    # 2. 调用预测函数
    result = predict_fn(data)

    # 3. 返回结果
    return jsonify(result)                     # 例如: {'text': 'xxx', 'pred_class': 'game'}


# 启动App应用.
if __name__ == '__main__':
    # 参1: ip地址, 参2:端口号, 参3: debug模式(仅开发阶段使用, 生产环境需关闭)
    app.run(host=conf.flask_host, port=conf.flask_port, debug=True)


