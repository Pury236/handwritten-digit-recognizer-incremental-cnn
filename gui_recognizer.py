import cv2
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageTk
import tensorflow as tf
import os
from datetime import datetime


class HandwrittenDigitRecognizer:
    def __init__(self, root):
        self.root = root
        self.root.title("手写数字识别系统 v3.0 增强版")
        self.root.geometry("1500x750")  # 放大窗口，确保所有内容完整显示
        self.root.resizable(False, False)

        # 加载训练好的模型
        try:
            self.model = tf.keras.models.load_model('mnist_cnn_model.h5')
            print("✅ 模型加载成功！")
        except:
            messagebox.showerror("错误", "未找到模型文件 mnist_cnn_model.h5\n请先运行 train_model.py 训练模型")
            self.root.destroy()
            return

        # 绘图相关变量
        self.image = Image.new('L', (280, 280), color=0)  # 280x280灰度图，黑色背景
        self.draw = ImageDraw.Draw(self.image)
        self.last_x = None
        self.last_y = None

        # 调试窗口相关变量
        self.debug_window = None
        self.debug_images = {}

        # 自定义数据集目录
        self.custom_dataset_dir = "自定义数据集"
        if not os.path.exists(self.custom_dataset_dir):
            os.makedirs(self.custom_dataset_dir)

        # 创建界面
        self.create_widgets()

        # 更新样本统计
        self.update_sample_stats()

    def create_widgets(self):
        # ========== 左侧：绘图区域 ==========
        left_frame = ttk.Frame(self.root, padding=15)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(left_frame, text="手写数字区域", font=("SimHei", 16)).pack(pady=8)

        self.canvas = tk.Canvas(left_frame, width=280, height=280, bg='black', cursor='cross', relief=tk.SUNKEN, bd=2)
        self.canvas.pack(pady=10)
        self.canvas.bind('<B1-Motion>', self.paint)
        self.canvas.bind('<ButtonRelease-1>', self.reset_last)

        # --- 核心功能：书写前先选择数字 ---
        select_frame = ttk.LabelFrame(left_frame, text="当前数字选择", padding=8)
        select_frame.pack(pady=8, fill=tk.X)

        ttk.Label(select_frame, text="我正在写数字：", font=("SimHei", 12)).pack(side=tk.LEFT, padx=5)

        self.digit_var = tk.IntVar(value=0)
        self.digit_spinbox = ttk.Spinbox(
            select_frame, from_=0, to=9, width=4,
            textvariable=self.digit_var, font=("SimHei", 16, "bold"),
            state="readonly", justify=tk.CENTER
        )
        self.digit_spinbox.pack(side=tk.LEFT, padx=5)

        ttk.Label(select_frame, text="(书写前先选择，保存时自动分类)",
                  font=("SimHei", 9), foreground="#7f8c8d").pack(side=tk.LEFT, padx=8)

        # 按钮第一行
        btn_frame1 = ttk.Frame(left_frame)
        btn_frame1.pack(pady=6)

        ttk.Button(btn_frame1, text="清除画布", command=self.clear_canvas, width=10).grid(row=0, column=0, padx=6)
        ttk.Button(btn_frame1, text="识别数字", command=self.recognize, width=10).grid(row=0, column=1, padx=6)
        ttk.Button(btn_frame1, text="上传图片", command=self.upload_image, width=10).grid(row=0, column=2, padx=6)

        # 按钮第二行
        btn_frame2 = ttk.Frame(left_frame)
        btn_frame2.pack(pady=6)

        ttk.Button(btn_frame2, text="保存到数据集", command=self.save_to_dataset, width=10).grid(row=0, column=0, padx=6)
        ttk.Button(btn_frame2, text="批量识别", command=self.batch_recognize, width=10).grid(row=0, column=1, padx=6)
        ttk.Button(btn_frame2, text="调试窗口", command=self.open_debug_window, width=10).grid(row=0, column=2, padx=6)

        # ========== 中间：识别结果区域 ==========
        mid_frame = ttk.Frame(self.root, padding=15)
        mid_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(mid_frame, text="识别结果", font=("SimHei", 16)).pack(pady=8)

        self.result_label = ttk.Label(mid_frame, text="请在左侧手写数字", font=("SimHei", 36), wraplength=280)
        self.result_label.pack(pady=15)

        ttk.Label(mid_frame, text="各数字概率分布", font=("SimHei", 14)).pack(pady=8)

        self.prob_labels = []
        for i in range(10):
            frame = ttk.Frame(mid_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=f"数字 {i}:", width=7, font=("SimHei", 10)).pack(side=tk.LEFT)
            progress = ttk.Progressbar(frame, length=180, mode='determinate')
            progress.pack(side=tk.LEFT, padx=6)
            prob_label = ttk.Label(frame, text="0.00%", width=7, font=("SimHei", 10))
            prob_label.pack(side=tk.LEFT)
            self.prob_labels.append((progress, prob_label))

        # ========== 右侧：数据集与增量训练 ==========
        right_frame = ttk.Frame(self.root, padding=15)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- 快速保存到数据集 ---
        save_box = ttk.LabelFrame(right_frame, text="快速保存到数据集", padding=8)
        save_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(save_box, text="点击数字按钮直接保存\n(默认使用左侧选择的数字)",
                  font=("SimHei", 9), foreground="#7f8c8d", wraplength=260).pack(pady=(0, 6))

        # 数字按钮 0-9
        btn_grid = ttk.Frame(save_box)
        btn_grid.pack()
        for i in range(10):
            row, col = i // 5, i % 5
            btn = ttk.Button(
                btn_grid, text=f"  {i}  ", width=5,
                command=lambda d=i: self.save_current_as(d)
            )
            btn.grid(row=row, column=col, padx=3, pady=3)

        # --- 识别错误修正 ---
        sep1 = ttk.Separator(right_frame, orient='horizontal')
        sep1.pack(fill=tk.X, pady=8)

        correct_box = ttk.LabelFrame(right_frame, text="识别错误修正", padding=8)
        correct_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(correct_box, text="如果识别错误，点击正确的数字保存：",
                  font=("SimHei", 9), foreground="#7f8c8d", wraplength=260).pack(pady=(0, 6))

        corr_grid = ttk.Frame(correct_box)
        corr_grid.pack()
        for i in range(10):
            row, col = i // 5, i % 5
            btn = ttk.Button(
                corr_grid, text=f"修正为 {i}", width=10,
                command=lambda d=i: self.save_corrected_sample(d)
            )
            btn.grid(row=row, column=col, padx=3, pady=3)

        # --- 数据集统计 ---
        sep2 = ttk.Separator(right_frame, orient='horizontal')
        sep2.pack(fill=tk.X, pady=8)

        stats_box = ttk.LabelFrame(right_frame, text="自定义数据集统计", padding=8)
        stats_box.pack(fill=tk.X, pady=(0, 8))

        self.stats_inner = ttk.Frame(stats_box)
        self.stats_inner.pack()

        self.sample_count_labels = []
        for i in range(10):
            row, col = i // 5, i % 5
            lbl = ttk.Label(self.stats_inner, text=f"数字 {i}: 0", font=("SimHei", 10), width=11, anchor=tk.W)
            lbl.grid(row=row, column=col, padx=2, pady=2, sticky=tk.W)
            self.sample_count_labels.append(lbl)

        self.total_samples_label = ttk.Label(
            stats_box, text="总计：0 个样本",
            font=("SimHei", 11, "bold"), foreground="#e74c3c"
        )
        self.total_samples_label.pack(pady=4)

        # --- 增量训练 ---
        sep3 = ttk.Separator(right_frame, orient='horizontal')
        sep3.pack(fill=tk.X, pady=8)

        train_box = ttk.LabelFrame(right_frame, text="增量训练", padding=8)
        train_box.pack(fill=tk.X)

        train_btn_frame = ttk.Frame(train_box)
        train_btn_frame.pack(pady=6)

        ttk.Button(train_btn_frame, text="开始训练", command=self.incremental_train, width=14).grid(row=0, column=0, padx=5)
        ttk.Button(train_btn_frame, text="刷新统计", command=self.update_sample_stats, width=10).grid(row=0, column=1, padx=5)

        self.train_status_label = ttk.Label(train_box, text="就绪", font=("SimHei", 10), foreground="#27ae60")
        self.train_status_label.pack(pady=4)

        self.train_progress = ttk.Progressbar(train_box, length=270, mode='determinate')
        self.train_progress.pack(pady=4)

        # --- 使用说明 ---
        sep4 = ttk.Separator(right_frame, orient='horizontal')
        sep4.pack(fill=tk.X, pady=8)

        tips_text = (
            "📖 快速使用指南：\n"
            "1. 先在左上角选择你要写的数字\n"
            "2. 在黑色画布上手写数字\n"
            "3. 点击【保存到数据集】自动分类保存\n"
            "   或直接点击右侧数字按钮保存\n"
            "4. 也可以先【识别数字】，错了再【修正】\n"
            "5. 收集足够样本后，点击【开始训练】\n"
            "6. 训练完成后，模型会更适应你的笔迹！"
        )
        tips = ttk.Label(right_frame, text=tips_text,
                         font=("SimHei", 9), foreground="#636e72",
                         justify=tk.LEFT, wraplength=270)
        tips.pack(pady=8)

    def paint(self, event):
        x, y = event.x, event.y
        if self.last_x and self.last_y:
            # 绘制白色粗线条，模拟手写笔
            self.canvas.create_line(self.last_x, self.last_y, x, y, fill='white', width=8,
                                    capstyle=tk.ROUND, smooth=tk.TRUE)
            self.draw.line([self.last_x, self.last_y, x, y], fill=255, width=8)
        self.last_x = x
        self.last_y = y

    def reset_last(self, event):
        self.last_x = None
        self.last_y = None

    def clear_canvas(self):
        """清除画布和所有内容"""
        self.canvas.delete("all")
        self.image = Image.new('L', (280, 280), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="请在左侧手写数字")
        for progress, prob_label in self.prob_labels:
            progress['value'] = 0
            prob_label.config(text="0.00%")
        # 清空调试窗口
        if self.debug_window and self.debug_window.winfo_exists():
            for label in self.debug_image_labels.values():
                label.config(image='')
            self.debug_images = {}

    def preprocess_image(self, img):
        """改进的图像预处理算法"""
        # 1. 转换为numpy数组
        original = np.array(img)
        self.debug_images['original'] = original.copy()

        # 2. 二值化处理
        _, binary = cv2.threshold(original, 127, 255, cv2.THRESH_BINARY)
        self.debug_images['binary'] = binary.copy()

        # 3. 找到数字的边界框并裁剪
        coords = cv2.findNonZero(binary)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            cropped = binary[y:y + h, x:x + w]
            self.debug_images['cropped'] = cropped.copy()

            # 4. 保持宽高比缩放到20x20
            max_size = 20
            if w > h:
                new_w, new_h = max_size, int(h * max_size / w)
            else:
                new_h, new_w = max_size, int(w * max_size / h)

            resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
            self.debug_images['resized'] = resized.copy()

            # 5. 轻微膨胀增强笔画
            kernel = np.ones((1, 1), np.uint8)
            enhanced = cv2.dilate(resized, kernel, iterations=1)
            self.debug_images['enhanced'] = enhanced.copy()

            # 6. 将数字放在28x28画布中心
            final_img = np.zeros((28, 28), dtype=np.uint8)
            offset_x = (28 - new_w) // 2
            offset_y = (28 - new_h) // 2
            final_img[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = enhanced
            self.debug_images['final'] = final_img.copy()
        else:
            # 如果没有找到数字，返回全黑图像
            final_img = np.zeros((28, 28), dtype=np.uint8)
            for key in ['cropped', 'resized', 'enhanced', 'final']:
                self.debug_images[key] = np.zeros((28, 28), dtype=np.uint8)

        # 7. 归一化
        final_img = final_img.astype('float32') / 255
        return final_img.reshape(1, 28, 28, 1)

    def recognize(self):
        """识别画布上的数字"""
        img_array = self.preprocess_image(self.image)
        predictions = self.model.predict(img_array, verbose=0)
        predicted_digit = np.argmax(predictions[0])
        confidence = predictions[0][predicted_digit] * 100

        # 更新结果显示
        self.result_label.config(text=f"{predicted_digit}\n(置信度: {confidence:.1f}%)")

        # 更新概率分布
        for i in range(10):
            prob = predictions[0][i] * 100
            self.prob_labels[i][0]['value'] = prob
            self.prob_labels[i][1].config(text=f"{prob:.2f}%")

        # 更新调试窗口
        if self.debug_window and self.debug_window.winfo_exists():
            self.update_debug_window()

    def save_current_as(self, digit):
        """将当前画布保存为指定数字"""
        self.preprocess_image(self.image)
        processed = self.debug_images['final'].copy()
        self._save_to_dataset(processed, digit)

    def save_to_dataset(self):
        """使用左侧选择的数字保存到数据集"""
        digit = self.digit_var.get()
        self.preprocess_image(self.image)
        processed = self.debug_images['final'].copy()
        self._save_to_dataset(processed, digit)

    def _save_to_dataset(self, processed_img, digit):
        """内部保存逻辑"""
        digit_dir = os.path.join(self.custom_dataset_dir, str(digit))
        if not os.path.exists(digit_dir):
            os.makedirs(digit_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 保存预处理后的输入图像（放大到280x280方便查看）
        img_to_save = (processed_img * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_to_save)
        pil_img = pil_img.resize((280, 280), Image.NEAREST)
        save_path = os.path.join(digit_dir, f"{timestamp}_数字{digit}_输入.png")
        pil_img.save(save_path)

        # 保存原始画布图像
        original_dir = os.path.join(digit_dir, "原始图像")
        if not os.path.exists(original_dir):
            os.makedirs(original_dir)
        original_save_path = os.path.join(original_dir, f"{timestamp}_数字{digit}_原始.png")
        self.image.save(original_save_path)

        # 更新统计信息
        self.update_sample_stats()

        # 反馈提示
        status_text = f"已保存为数字 {digit}"
        self.train_status_label.config(text=status_text, foreground="#27ae60")
        print(f"✅ 样本已保存: {save_path}")

    def save_corrected_sample(self, correct_digit):
        """修正识别错误后保存样本"""
        img_array = self.preprocess_image(self.image)
        processed = self.debug_images['final'].copy()

        # 预测结果仅用于文件名标注
        predictions = self.model.predict(img_array, verbose=0)
        predicted_digit = np.argmax(predictions[0])

        digit_dir = os.path.join(self.custom_dataset_dir, str(correct_digit))
        if not os.path.exists(digit_dir):
            os.makedirs(digit_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        img_to_save = (processed * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_to_save)
        pil_img = pil_img.resize((280, 280), Image.NEAREST)
        save_path = os.path.join(digit_dir, f"{timestamp}_预测{predicted_digit}_修正为{correct_digit}.png")
        pil_img.save(save_path)

        # 保存原始画布
        original_dir = os.path.join(digit_dir, "原始图像")
        if not os.path.exists(original_dir):
            os.makedirs(original_dir)
        original_save_path = os.path.join(original_dir, f"{timestamp}_预测{predicted_digit}_修正为{correct_digit}_原始.png")
        self.image.save(original_save_path)

        self.update_sample_stats()

        status_text = f"已保存为数字 {correct_digit}"
        if predicted_digit != correct_digit:
            status_text += f" (预测: {predicted_digit} → 修正: {correct_digit})"
        self.train_status_label.config(text=status_text, foreground="#27ae60")
        print(f"✅ 样本已保存: {save_path}")

    def update_sample_stats(self):
        """更新自定义数据集样本统计"""
        total = 0
        for i in range(10):
            digit_dir = os.path.join(self.custom_dataset_dir, str(i))
            if os.path.exists(digit_dir):
                count = len([f for f in os.listdir(digit_dir)
                           if f.endswith('.png') and os.path.isfile(os.path.join(digit_dir, f))])
                total += count
                self.sample_count_labels[i].config(text=f"数字 {i}: {count}")
            else:
                self.sample_count_labels[i].config(text=f"数字 {i}: 0")

        self.total_samples_label.config(text=f"总计：{total} 个样本")

        if total == 0:
            self.train_status_label.config(text="暂无样本，请先保存一些手写数字", foreground="#e74c3c")

    def incremental_train(self):
        """使用自定义数据集进行增量训练"""
        total_samples = 0
        for i in range(10):
            digit_dir = os.path.join(self.custom_dataset_dir, str(i))
            if os.path.exists(digit_dir):
                count = len([f for f in os.listdir(digit_dir)
                           if f.endswith('.png') and os.path.isfile(os.path.join(digit_dir, f))])
                total_samples += count

        if total_samples == 0:
            messagebox.showwarning("警告", "自定义数据集为空！请先保存一些手写数字样本。")
            return

        if not messagebox.askyesno("确认训练",
                                  f"找到 {total_samples} 个自定义样本。\n"
                                  f"增量训练会微调模型，使其更适应你的笔迹。\n"
                                  f"训练过程中程序可能会暂时无响应。\n\n"
                                  f"确定开始训练吗？"):
            return

        self.train_status_label.config(text="正在加载自定义数据...", foreground="#f39c12")
        self.root.update()

        # 加载自定义数据集
        custom_images = []
        custom_labels = []

        for digit in range(10):
            digit_dir = os.path.join(self.custom_dataset_dir, str(digit))
            if not os.path.exists(digit_dir):
                continue

            png_files = [f for f in os.listdir(digit_dir)
                        if f.endswith('.png') and os.path.isfile(os.path.join(digit_dir, f))]

            for filename in png_files:
                filepath = os.path.join(digit_dir, filename)
                try:
                    img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
                    img = img.astype('float32') / 255
                    custom_images.append(img)
                    custom_labels.append(digit)
                except Exception as e:
                    print(f"❌ 无法读取 {filepath}: {e}")

        if len(custom_images) == 0:
            messagebox.showerror("错误", "没有加载到有效的图像！")
            self.train_status_label.config(text="加载失败", foreground="#e74c3c")
            return

        custom_images = np.array(custom_images).reshape(-1, 28, 28, 1)
        custom_labels = tf.keras.utils.to_categorical(custom_labels, 10)

        self.train_status_label.config(text=f"已加载 {len(custom_images)} 个样本，开始训练...", foreground="#f39c12")
        self.train_progress['value'] = 10
        self.root.update()

        # 使用较小的学习率防止灾难性遗忘
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        self.train_progress['value'] = 20
        self.root.update()

        # 计算类别权重，解决样本不平衡问题
        class_counts = {}
        for i in range(10):
            digit_dir = os.path.join(self.custom_dataset_dir, str(i))
            if os.path.exists(digit_dir):
                count = len([f for f in os.listdir(digit_dir)
                           if f.endswith('.png') and os.path.isfile(os.path.join(digit_dir, f))])
                class_counts[i] = max(count, 1)
            else:
                class_counts[i] = 0

        max_count = max(class_counts.values())
        class_weight = {}
        for i in range(10):
            weight = max_count / max(class_counts[i], 1)
            class_weight[i] = min(weight, 10.0)

        self.train_progress['value'] = 30
        self.root.update()

        # 自定义进度回调
        class ProgressCallback(tf.keras.callbacks.Callback):
            def __init__(self, progress_bar, status_label, total_epochs):
                self.progress_bar = progress_bar
                self.status_label = status_label
                self.total_epochs = total_epochs

            def on_epoch_end(self, epoch, logs=None):
                progress = 30 + ((epoch + 1) / self.total_epochs) * 60
                self.progress_bar['value'] = progress
                acc = logs.get('accuracy', 0) * 100
                loss_val = logs.get('loss', 0)
                self.status_label.config(
                    text=f"训练中 第 {epoch+1}/{self.total_epochs} 轮 - 准确率: {acc:.1f}% - 损失: {loss_val:.4f}",
                    foreground="#f39c12"
                )
                try:
                    self.progress_bar.master.update()
                except:
                    pass

        # 根据样本数量自动调整训练轮数
        epochs = min(20, max(5, len(custom_images) * 2))
        self.train_progress['value'] = 30

        try:
            history = self.model.fit(
                custom_images, custom_labels,
                epochs=epochs,
                batch_size=min(32, len(custom_images)),
                validation_split=0.2,
                class_weight=class_weight,
                verbose=0,
                callbacks=[ProgressCallback(self.train_progress, self.train_status_label, epochs)]
            )

            self.train_progress['value'] = 95
            self.model.save('mnist_cnn_model.h5')
            self.train_progress['value'] = 100

            final_acc = history.history['accuracy'][-1] * 100
            val_acc = history.history.get('val_accuracy', [0])[-1] * 100

            self.train_status_label.config(
                text=f"训练完成！准确率: {final_acc:.1f}% (验证集: {val_acc:.1f}%)",
                foreground="#27ae60"
            )

            messagebox.showinfo("训练完成",
                               f"🎉 增量训练成功完成！\n\n"
                               f"训练数据: {len(custom_images)} 个样本\n"
                               f"训练轮数: {epochs}\n"
                               f"最终准确率: {final_acc:.1f}%\n"
                               f"验证集准确率: {val_acc:.1f}%\n\n"
                               f"模型已保存为 mnist_cnn_model.h5\n"
                               f"现在模型会更准确地识别你的笔迹！")

            print(f"✅ 训练完成！最终准确率: {final_acc:.1f}%")

        except Exception as e:
            self.train_status_label.config(text=f"训练失败: {str(e)[:50]}", foreground="#e74c3c")
            self.train_progress['value'] = 0
            messagebox.showerror("训练失败", f"训练过程中发生错误:\n{str(e)}")

    def upload_image(self):
        """上传图片进行识别"""
        file_path = filedialog.askopenfilename(
            title="选择图片文件",
            filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp")]
        )
        if file_path:
            try:
                # 打开图片并转换为灰度图
                img = Image.open(file_path).convert('L')
                # 调整大小并显示在画布上
                img = img.resize((280, 280))
                self.image = img
                self.draw = ImageDraw.Draw(self.image)

                # 更新画布显示
                self.tk_image = ImageTk.PhotoImage(img)
                self.canvas.delete("all")
                self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)

                # 自动识别
                self.recognize()
            except Exception as e:
                messagebox.showerror("错误", f"无法打开图片: {str(e)}")

    def open_debug_window(self):
        """打开调试窗口，显示预处理各步骤的图像"""
        if self.debug_window and self.debug_window.winfo_exists():
            self.debug_window.lift()
            return

        self.debug_window = tk.Toplevel(self.root)
        self.debug_window.title("预处理调试窗口")
        self.debug_window.geometry("800x500")
        self.debug_window.resizable(False, False)

        titles = [
            "1. 原始图像",
            "2. 二值化图像",
            "3. 裁剪后的数字",
            "4. 缩放至20x20",
            "5. 笔画增强",
            "6. 最终输入(28x28)"
        ]

        self.debug_image_labels = {}

        # 创建网格布局显示6个步骤
        for i, title in enumerate(titles):
            row = i // 3
            col = i % 3

            frame = ttk.Frame(self.debug_window, padding=10)
            frame.grid(row=row, column=col, padx=10, pady=10)

            ttk.Label(frame, text=title, font=("SimHei", 12)).pack(pady=5)

            # 创建图像显示标签
            canvas = tk.Canvas(frame, width=140, height=140, bg='white', relief=tk.SUNKEN, bd=2)
            canvas.pack()
            self.debug_image_labels[title] = canvas

        # 如果已经有识别结果，立即更新调试窗口
        if self.debug_images:
            self.update_debug_window()

    def update_debug_window(self):
        """更新调试窗口中的所有图像"""
        # 图像键与标题的对应关系
        key_to_title = {
            'original': "1. 原始图像",
            'binary': "2. 二值化图像",
            'cropped': "3. 裁剪后的数字",
            'resized': "4. 缩放至20x20",
            'enhanced': "5. 笔画增强",
            'final': "6. 最终输入(28x28)"
        }

        for key, title in key_to_title.items():
            if key in self.debug_images:
                img_array = self.debug_images[key]
                # 放大图像以便查看（28x28放大到140x140）
                img_resized = cv2.resize(img_array, (140, 140), interpolation=cv2.INTER_NEAREST)
                # 转换为PIL图像并显示
                pil_img = Image.fromarray(img_resized)
                tk_img = ImageTk.PhotoImage(pil_img)

                canvas = self.debug_image_labels[title]
                canvas.delete("all")
                canvas.create_image(0, 0, anchor=tk.NW, image=tk_img)
                # 保持引用防止被垃圾回收
                canvas.image = tk_img

    def batch_recognize(self):
        """批量识别文件夹中的所有图片"""
        folder_path = filedialog.askdirectory(title="选择包含图片的文件夹")
        if not folder_path:
            return

        # 支持的图片格式
        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp')
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(image_extensions)]

        if not image_files:
            messagebox.showwarning("警告", "所选文件夹中没有找到图片文件")
            return

        # 创建结果保存目录
        result_dir = os.path.join(folder_path, "批量识别结果")
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)

        # 批量识别
        success_count = 0
        fail_count = 0
        results = []

        for filename in image_files:
            try:
                file_path = os.path.join(folder_path, filename)
                img = Image.open(file_path).convert('L')
                img = img.resize((280, 280))

                # 临时替换图像进行预处理，不影响当前画布
                old_image = self.image
                self.image = img
                img_array = self.preprocess_image(img)
                self.image = old_image

                predictions = self.model.predict(img_array, verbose=0)
                predicted_digit = np.argmax(predictions[0])
                confidence = predictions[0][predicted_digit] * 100

                result_text = f"{filename}: 识别为 {predicted_digit} (置信度: {confidence:.1f}%)"
                results.append(result_text)
                print(result_text)

                # 保存识别后的图像
                save_path = os.path.join(result_dir, f"{os.path.splitext(filename)[0]}_识别为{predicted_digit}.png")
                img.save(save_path)

                success_count += 1
            except Exception as e:
                fail_count += 1
                results.append(f"{filename}: 识别失败 - {str(e)}")
                print(f"❌ {filename}: 识别失败 - {str(e)}")

        # 保存汇总结果
        summary_path = os.path.join(result_dir, "识别汇总.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"批量识别结果汇总\n")
            f.write(f"总文件数: {len(image_files)}\n")
            f.write(f"成功: {success_count}\n")
            f.write(f"失败: {fail_count}\n\n")
            f.write("详细结果:\n")
            for result in results:
                f.write(result + "\n")

        messagebox.showinfo("批量识别完成",
                           f"总文件数: {len(image_files)}\n"
                           f"成功: {success_count}\n"
                           f"失败: {fail_count}\n\n"
                           f"结果已保存到:\n{result_dir}")


if __name__ == "__main__":
    # 关闭TensorFlow冗余日志
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

    root = tk.Tk()
    app = HandwrittenDigitRecognizer(root)
    root.mainloop()