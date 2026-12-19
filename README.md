# 基于 CNN 的实时手写数字识别与可视化系统

## 📖 项目简介
本项目是一个端到端的手写数字识别 Web 应用。前端使用 HTML5 Canvas 实现画板交互，后端采用 Flask 提供 RESTful API，底层基于 PyTorch 构建 CNN 模型，支持实时推理与概率可视化。

## ✨ 核心特性
- **卷积神经网络识别**：基于 PyTorch 构建 CNN，训练脚本会打印测试集准确率作为参考。
- **数据增强训练**：引入随机平移与缩放（`RandomAffine`），提升模型对非标准字体的鲁棒性。
- **智能图像预处理**：集成“边界裁剪 + 质心居中”算法，消除输入图像的位置偏差。
- **可视化反馈**：实时展示 Softmax 输出的 0-9 概率分布，并提供 28x28 模型视角调试图。

## 🛠️ 技术栈
- **深度学习**：PyTorch, Torchvision
- **后端**：Flask, NumPy, Pillow (PIL)
- **前端**：HTML5 Canvas, JavaScript (Fetch API), CSS3

## 🚀 快速开始
1. 克隆项目并进入目录
2. 创建并激活虚拟环境
3. 安装依赖：`pip install -r requirements.txt`
4. 训练模型（可选，仓库已附带训练好的权重 `weights/mnist_cnn.pth`）：`python pytorch_mnist.py`
5. 启动 Web 服务：`python app.py`
6. 浏览器访问 `http://127.0.0.1:5000`

> 默认以非调试模式运行，仅监听本机回环地址。本地调试时可设置 `FLASK_DEBUG=1` 开启热重载。
> 运行日志输出到终端和 `app.log`，该文件已被 `.gitignore` 忽略。

## 📂 项目结构
基于CNN 的实时手写数字识别与可视化终端
│
├── templates/               
│   └── index.html
│
├── models/                  
│   └── CNN.py              
│
├── weights/                 
│   └── mnist_cnn.pth       
│
├── app.py                   
├── pytorch_mnist.py                
│
├── requirements.txt         
├── .gitignore               
└── README.md                