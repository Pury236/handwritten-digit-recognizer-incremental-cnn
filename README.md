# 手写数字识别系统 (MNIST CNN)

基于卷积神经网络（CNN）的手写数字识别系统，包含完整的训练、识别和增量学习功能。

## 功能特性

- **手写绘图识别** - 在画布上手写数字，实时识别
- **图片上传识别** - 支持上传图片文件进行识别
- **批量识别** - 批量处理文件夹中的图片
- **自定义数据集** - 收集手写样本，构建个人数据集
- **增量训练** - 基于自定义数据集微调模型，适应个人笔迹
- **识别错误修正** - 识别错误后可手动修正并保存样本
- **预处理调试** - 可视化展示图像预处理的每个步骤

## 环境要求

- Python 3.8+
- TensorFlow 2.x
- OpenCV
- NumPy
- Matplotlib
- Pillow
- Tkinter（Python 标准库，通常无需额外安装）

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/Pury236/handwritten-digit-recognizer-incremental-cnn.git
cd handwritten-digit-recognizer-incremental-cnn
```

### 2. 安装依赖

推荐使用虚拟环境：

```bash
# 创建虚拟环境（可选）
python -m venv venv

# Windows 激活虚拟环境
venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 运行程序

#### 直接使用预训练模型进行识别

```bash
python gui_recognizer.py
```

#### 从零开始训练模型

```bash
python train_model.py
```

#### 绘制训练曲线

```bash
python plot_results.py
```

## 项目结构

```
handwritten-digit-recognizer-incremental-cnn/
├── gui_recognizer.py      # 主程序 - 图形界面手写数字识别
├── train_model.py         # 训练脚本 - 训练CNN模型
├── plot_results.py        # 绘图脚本 - 绘制训练曲线
├── mnist_cnn_model.h5     # 预训练模型（可直接使用）
├── training_curve.png     # 训练曲线图
├── training_history.pkl   # 训练历史数据
├── requirements.txt       # 依赖清单
└── README.md              # 项目说明文档
```

## 使用说明

1. **识别数字**：在黑色画布上用手写笔或鼠标书写数字，点击"识别数字"按钮
2. **保存样本**：选择正确的数字后，点击"保存到数据集"收集手写样本
3. **修正错误**：如果识别错误，点击右侧"修正为 X"按钮保存并修正
4. **增量训练**：收集足够样本后，点击"开始训练"让模型适应你的笔迹

## 模型架构

- 卷积层 1：32 个 3×3 卷积核 + ReLU + 2×2 最大池化
- 卷积层 2：64 个 3×3 卷积核 + ReLU + 2×2 最大池化
- 卷积层 3：64 个 3×3 卷积核 + ReLU
- 全连接层：64 个神经元 + ReLU + Dropout(0.5)
- 输出层：10 个神经元 + Softmax

## 数据集

- 基础训练：MNIST 数据集（60,000 张训练图片 + 10,000 张测试图片）
- 增量训练：用户自定义数据集（个人手写样本）

## License

MIT License
