"""
演示Flask
"""

from flask import Flask, send_file, render_template

# 创建app对象
app = Flask(__name__)

# 创建接口
@app.route('/', methods=['GET'])             # 这个/代表: http://ip地址:端口号/
def index():
    return render_template('index.html')

# 定义图片访问接口
@app.route('/juicer.jpg', methods=['GET'])             # 这个/mc.jpg代表: http://ip地址:端口号/mc.jpg
def image():
    return send_file('imgs/mc.jpg', mimetype='image/jpg')

# 启动
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
