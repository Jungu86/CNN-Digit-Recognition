from flask import Flask, request, render_template, jsonify
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import base64
import io
import re
import numpy as np
import logging
import os
from models.CNN import CNN

# 设置日志格式：时间 - 级别 - 信息
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("app.log", encoding="utf-8"), # 输出到文件
        logging.StreamHandler()                           # 输出到终端
    ]
)

logging.info("🚀 正在启动 Web 服务...")
app = Flask(__name__)

# ================= 2. 加载模型 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.info(f"当前使用的计算设备: {device}")

model = CNN().to(device)

# 检查权重文件
weight_path = "weights/mnist_cnn.pth"
if not os.path.exists(weight_path):
    logging.error(f"找不到模型权重文件: {weight_path}，请先运行 pytorch_mnist.py 训练模型！")
    raise FileNotFoundError(f"缺少文件: {weight_path}")

model.load_state_dict(torch.load(weight_path, map_location=device))
model.eval() 
logging.info("✅ 模型加载成功！")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)) 
])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(silent=True)
        if not data or 'image' not in data:
            return jsonify({'error': '请求体必须包含 image 字段'}), 400
        image_data = data['image']
        
        # 1. 解码前端图片
        image_data = re.sub('^data:image/.+;base64,', '', image_data)
        img = Image.open(io.BytesIO(base64.b64decode(image_data)))
        
        # 2. 图像处理
        img = img.convert('L')
        bbox = img.getbbox()
        if bbox is None: 
            logging.warning("用户提交了空画板。")
            return jsonify({'error': '画板是空的', 'prediction': -1, 'probabilities': [0.0]*10}), 400
        
        img = img.crop(bbox)
        img.thumbnail((20, 20), Image.Resampling.LANCZOS)
        
        new_img = Image.new('L', (28, 28), 0)
        x_offset = (28 - img.size[0]) // 2
        y_offset = (28 - img.size[1]) // 2
        new_img.paste(img, (x_offset, y_offset))
        
        # 3. 质心居中算法
        img_array = np.array(new_img)
        coords = np.argwhere(img_array > 0)
        if len(coords) > 0:
            cy, cx = coords.mean(axis=0)
            shift_x = 14 - cx
            shift_y = 14 - cy
            new_img = new_img.transform(
                new_img.size, 
                Image.AFFINE, 
                (1, 0, -shift_x, 0, 1, -shift_y), 
                resample=Image.BICUBIC
            )

        # 4. 将 28x28 的图片转为 base64 发给前端显示
        buffered = io.BytesIO()
        new_img.save(buffered, format="PNG")
        debug_image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

        # 5. 转 Tensor 并推理
        tensor_img = transform(new_img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(tensor_img)
            probabilities = F.softmax(outputs, dim=1)[0]
            probs_list = [float(round(p, 4)) for p in probabilities.tolist()]
            predicted_digit = probabilities.argmax().item()

        # 记录预测日志
        logging.info(f"识别请求成功 | 预测结果: {predicted_digit} | 置信度: {probs_list[predicted_digit]*100:.2f}%")

        return jsonify({
            'prediction': predicted_digit,
            'probabilities': probs_list,
            'debug_image': f"data:image/png;base64,{debug_image_base64}" 
        })
        
    except Exception as e:
        logging.error(f"服务器发生异常: {str(e)}", exc_info=True)
        return jsonify({'error': '服务器内部错误', 'prediction': -1, 'probabilities': [0.0]*10}), 500

if __name__ == '__main__':
    # 调试模式通过环境变量开启，避免把 debug=True 带进生产环境
    app.run(host="127.0.0.1", port=5000, debug=os.getenv("FLASK_DEBUG") == "1")