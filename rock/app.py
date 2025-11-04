import os
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, send_file, abort, session
from io import BytesIO
from PIL import Image

# 初始化Flask应用
app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'a-safe-secret-key-for-deployment')  # 建议在Zeabur中配置真实密钥

# 允许的图片格式
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# 核心算法：计算粗糙感图
def calculate_roughness_map(image_data, window_size=21):
    nparr = np.frombuffer(image_data, np.uint8)
    bgr_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr_image is None:
        return None, None
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    height, width = rgb_image.shape[:2]
    
    if window_size % 2 == 0:
        window_size += 1
    radius = window_size // 2
    padded_image = cv2.copyMakeBorder(rgb_image, radius, radius, radius, radius, cv2.BORDER_REPLICATE)
    dark_channel = np.zeros((height, width), dtype=np.uint8)
    
    for i in range(height):
        for j in range(width):
            window = padded_image[i:i+window_size, j:j+window_size]
            min_rgb = np.min(window, axis=2)
            min_val = np.min(min_rgb)
            dark_channel[i, j] = min_val
    
    normalized_dark_channel = cv2.normalize(dark_channel, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    roughness_map = 255 - normalized_dark_channel
    return roughness_map

# 上传页面路由
@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return 'No file part'
        file = request.files['file']
        if file.filename == '':
            return 'No selected file'
        if file and allowed_file(file.filename):
            image_data = file.read()
            rough_map = calculate_roughness_map(image_data)
            if rough_map is not None:
                is_success, buffer = cv2.imencode(".jpg", rough_map)
                session['result_image'] = buffer.tobytes()
                return redirect(url_for('show_result'))
            else:
                return "Error processing the image."
    return render_template('upload.html')

# 结果页面路由
@app.route('/result')
def show_result():
    if 'result_image' not in session:
        abort(404)
    return render_template('result.html', result_image_url=url_for('get_result_image'))

# 提供结果图片的路由
@app.route('/get_result_image')
def get_result_image():
    if 'result_image' not in session:
        abort(404)
    return send_file(BytesIO(session['result_image']), mimetype='image/jpeg')

# 启动应用（适配Zeabur端口）
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)