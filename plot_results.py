import pickle
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# 直接加载Windows系统自带的黑体字体文件（100%存在）
font_path = r'C:\Windows\Fonts\simhei.ttf'
chinese_font = FontProperties(fname=font_path, size=12)
title_font = FontProperties(fname=font_path, size=14)


def plot_training_curves():
    # 加载保存的训练历史
    try:
        with open('training_history.pkl', 'rb') as f:
            history = pickle.load(f)
        print("✅ 成功加载训练历史数据")
    except FileNotFoundError:
        print("❌ 未找到训练历史文件，请先运行 train_model.py")
        return

    # 创建画布
    plt.figure(figsize=(12, 5), dpi=100)

    # 绘制准确率曲线
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], 'b-', linewidth=2, label='训练准确率')
    plt.plot(history['val_accuracy'], 'r--', linewidth=2, label='验证准确率')
    plt.title('模型准确率变化曲线', fontproperties=title_font, pad=10)
    plt.xlabel('训练轮次 (Epoch)', fontproperties=chinese_font)
    plt.ylabel('准确率', fontproperties=chinese_font)
    plt.legend(prop=chinese_font)
    plt.grid(True, alpha=0.3)
    plt.ylim(0.85, 1.0)  # 放大准确率区间，让变化更明显

    # 绘制损失曲线
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], 'b-', linewidth=2, label='训练损失')
    plt.plot(history['val_loss'], 'r--', linewidth=2, label='验证损失')
    plt.title('模型损失变化曲线', fontproperties=title_font, pad=10)
    plt.xlabel('训练轮次 (Epoch)', fontproperties=chinese_font)
    plt.ylabel('损失值', fontproperties=chinese_font)
    plt.legend(prop=chinese_font)
    plt.grid(True, alpha=0.3)

    # 调整布局并保存
    plt.tight_layout()
    plt.savefig('training_curve.png', dpi=300, bbox_inches='tight')
    print("✅ 训练曲线已保存为 training_curve.png (300dpi高清，中文显示正常)")
    plt.show()


if __name__ == "__main__":
    plot_training_curves()