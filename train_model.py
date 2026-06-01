import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import pickle


def load_mnist_data():
    """加载并预处理MNIST数据集"""
    print("正在加载MNIST数据集...")
    (train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()

    # 数据归一化和形状调整
    train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255
    test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255

    # 转换为one-hot编码
    train_labels = tf.keras.utils.to_categorical(train_labels, 10)
    test_labels = tf.keras.utils.to_categorical(test_labels, 10)

    print(f"训练集大小: {train_images.shape}")
    print(f"测试集大小: {test_images.shape}")

    return (train_images, train_labels), (test_images, test_labels)


def build_cnn_model():
    """构建卷积神经网络模型"""
    model = models.Sequential([
        # 第一层：卷积+池化，提取低级特征（边缘、线条）
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),

        # 第二层：卷积+池化，提取中级特征（纹理、形状）
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # 第三层：卷积，提取高级特征（数字整体结构）
        layers.Conv2D(64, (3, 3), activation='relu'),

        # 分类器部分
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),  # 防止过拟合
        layers.Dense(10, activation='softmax')
    ])

    # 编译模型
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def train_and_save_model():
    """训练模型并保存结果"""
    # 加载数据
    (train_images, train_labels), (test_images, test_labels) = load_mnist_data()

    # 构建模型
    model = build_cnn_model()
    print("\n模型结构:")
    model.summary()

    # 训练模型
    print("\n开始训练模型...")
    history = model.fit(
        train_images, train_labels,
        epochs=10,
        batch_size=64,
        validation_split=0.1  # 10%训练数据作为验证集
    )

    # 在测试集上评估最终性能
    print("\n在测试集上评估模型...")
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
    print(f"测试集最终准确率: {test_acc:.4f}")

    # 保存模型权重（用于GUI识别）
    model.save('mnist_cnn_model.h5')
    print("\n模型已保存为 mnist_cnn_model.h5")

    # 保存训练历史（用于后续绘图，无需重训）
    with open('training_history.pkl', 'wb') as f:
        pickle.dump(history.history, f)
    print("训练历史已保存为 training_history.pkl")

    return test_acc


if __name__ == "__main__":
    train_and_save_model()