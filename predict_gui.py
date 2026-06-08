import os
import sys
import importlib.util


def configure_qt_platform_plugin():
    if os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH"):
        return

    pyqt_spec = importlib.util.find_spec("PyQt5")
    if pyqt_spec is None or pyqt_spec.origin is None:
        return

    pyqt_dir = os.path.dirname(pyqt_spec.origin)
    platforms_dir = os.path.join(pyqt_dir, "Qt5", "plugins", "platforms")
    if os.path.exists(platforms_dir):
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = platforms_dir


configure_qt_platform_plugin()

sys.path.append('C:/Users/cheng/AppData/Roaming/Python/Python313/site-packages')

import cv2
import torch
import numpy as np
from PIL import Image
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QProgressBar, QGroupBox,
    QTextEdit, QSplitter, QFrame
)
from PyQt5.QtGui import QPixmap, QImage, QPalette, QColor, QFont
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from ultralytics import YOLO
from segmentation_algorithms import load_unet_checkpoint, segment_yolo_rois

class DetectionThread(QThread):
    progress_updated = pyqtSignal(int)
    detection_finished = pyqtSignal(np.ndarray, np.ndarray, str)
    error_occurred = pyqtSignal(str)
    
    def __init__(self, image_path, yolo_model, unet_model, device):
        super().__init__()
        self.image_path = image_path
        self.yolo_model = yolo_model
        self.unet_model = unet_model
        self.device = device
    
    def run(self):
        try:
            self.progress_updated.emit(10)
            
            img = cv2.imread(self.image_path)
            if img is None:
                self.error_occurred.emit("无法读取图片")
                return
            
            self.progress_updated.emit(30)
            
            results = self.yolo_model(img, conf=0.25)
            annotated_img = results[0].plot()
            
            self.progress_updated.emit(60)
            
            if self.unet_model is not None:
                overlay, _, _ = segment_yolo_rois(
                    img,
                    results[0].boxes,
                    self.unet_model,
                    self.device,
                    base_threshold=0.5,
                    class_names=getattr(self.yolo_model, 'names', None),
                )
            else:
                overlay = img
            
            self.progress_updated.emit(90)
            
            self.detection_finished.emit(annotated_img, overlay, self.image_path)
            
        except Exception as e:
            self.error_occurred.emit(str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("墙面裂缝识别系统")
        self.setGeometry(100, 100, 1400, 800)
        
        self.yolo_model = None
        self.unet_model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.init_ui()
        
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setFixedWidth(280)
        left_panel.setStyleSheet("background-color: #f8f9fa; border-right: 1px solid #e9ecef;")
        
        title_label = QLabel("墙面裂缝识别")
        title_label.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        title_label.setStyleSheet("color: #2d5a27;")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setFixedHeight(60)
        left_layout.addWidget(title_label)
        
        model_group = QGroupBox("模型管理")
        model_group.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        model_group.setStyleSheet("QGroupBox { border: 2px solid #4caf50; border-radius: 8px; margin-top: 10px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px 0 5px; color: #2d5a27; }")
        model_layout = QVBoxLayout(model_group)
        
        self.yolo_status = QLabel("YOLO模型: 未加载")
        self.yolo_status.setFont(QFont("Microsoft YaHei", 10))
        self.yolo_status.setStyleSheet("color: #666;")
        model_layout.addWidget(self.yolo_status)
        
        self.yolo_button = QPushButton("加载 YOLO 模型")
        self.yolo_button.clicked.connect(self.load_yolo_model)
        self.style_green_button(self.yolo_button)
        model_layout.addWidget(self.yolo_button)
        
        self.unet_status = QLabel("UNet模型: 未加载")
        self.unet_status.setFont(QFont("Microsoft YaHei", 10))
        self.unet_status.setStyleSheet("color: #666;")
        model_layout.addWidget(self.unet_status)
        
        self.unet_button = QPushButton("加载 UNet 模型")
        self.unet_button.clicked.connect(self.load_unet_model)
        self.style_green_button(self.unet_button)
        model_layout.addWidget(self.unet_button)
        
        self.load_both_button = QPushButton("同时加载两个模型")
        self.load_both_button.clicked.connect(self.load_both_models)
        self.style_green_button(self.load_both_button)
        model_layout.addWidget(self.load_both_button)
        
        left_layout.addWidget(model_group)
        
        image_group = QGroupBox("图像选择")
        image_group.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        image_group.setStyleSheet("QGroupBox { border: 2px solid #4caf50; border-radius: 8px; margin-top: 10px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px 0 5px; color: #2d5a27; }")
        image_layout = QVBoxLayout(image_group)
        
        self.image_path_label = QLabel("未选择图片")
        self.image_path_label.setFont(QFont("Microsoft YaHei", 10))
        self.image_path_label.setStyleSheet("color: #666; word-wrap: break-word;")
        image_layout.addWidget(self.image_path_label)
        
        self.select_button = QPushButton("选择图片")
        self.select_button.clicked.connect(self.select_image)
        self.style_green_button(self.select_button)
        image_layout.addWidget(self.select_button)
        
        self.detect_button = QPushButton("开始检测")
        self.detect_button.clicked.connect(self.start_detection)
        self.detect_button.setEnabled(False)
        self.style_green_button(self.detect_button)
        image_layout.addWidget(self.detect_button)
        
        left_layout.addWidget(image_group)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("QProgressBar { border: 2px solid #4caf50; border-radius: 5px; text-align: center; } QProgressBar::chunk { background-color: #4caf50; }")
        self.progress_bar.setVisible(False)
        left_layout.addWidget(self.progress_bar)
        
        info_group = QGroupBox("检测信息")
        info_group.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        info_group.setStyleSheet("QGroupBox { border: 2px solid #4caf50; border-radius: 8px; margin-top: 10px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px 0 5px; color: #2d5a27; }")
        info_layout = QVBoxLayout(info_group)
        
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setFont(QFont("Microsoft YaHei", 10))
        self.info_text.setStyleSheet("background-color: #fff; border: 1px solid #ddd; border-radius: 5px;")
        info_layout.addWidget(self.info_text)
        
        left_layout.addWidget(info_group)
        
        left_layout.addStretch(1)
        
        device_label = QLabel(f"设备: {self.device.upper()}")
        device_label.setFont(QFont("Microsoft YaHei", 10))
        device_label.setStyleSheet("color: #2d5a27; text-align: center;")
        device_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(device_label)
        
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        splitter = QSplitter(Qt.Horizontal)
        
        original_frame = QFrame()
        original_frame.setStyleSheet("border: 2px solid #4caf50; border-radius: 8px;")
        original_layout = QVBoxLayout(original_frame)
        original_title = QLabel("原始图像")
        original_title.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        original_title.setStyleSheet("color: #2d5a27; padding: 5px;")
        original_title.setAlignment(Qt.AlignCenter)
        original_layout.addWidget(original_title)
        self.original_label = QLabel()
        self.original_label.setAlignment(Qt.AlignCenter)
        self.original_label.setStyleSheet("background-color: #fff;")
        original_layout.addWidget(self.original_label)
        splitter.addWidget(original_frame)
        
        detect_frame = QFrame()
        detect_frame.setStyleSheet("border: 2px solid #4caf50; border-radius: 8px;")
        detect_layout = QVBoxLayout(detect_frame)
        detect_title = QLabel("目标检测结果")
        detect_title.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        detect_title.setStyleSheet("color: #2d5a27; padding: 5px;")
        detect_title.setAlignment(Qt.AlignCenter)
        detect_layout.addWidget(detect_title)
        self.detect_label = QLabel()
        self.detect_label.setAlignment(Qt.AlignCenter)
        self.detect_label.setStyleSheet("background-color: #fff;")
        detect_layout.addWidget(self.detect_label)
        splitter.addWidget(detect_frame)
        
        seg_frame = QFrame()
        seg_frame.setStyleSheet("border: 2px solid #4caf50; border-radius: 8px;")
        seg_layout = QVBoxLayout(seg_frame)
        seg_title = QLabel("分割结果")
        seg_title.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        seg_title.setStyleSheet("color: #2d5a27; padding: 5px;")
        seg_title.setAlignment(Qt.AlignCenter)
        seg_layout.addWidget(seg_title)
        self.seg_label = QLabel()
        self.seg_label.setAlignment(Qt.AlignCenter)
        self.seg_label.setStyleSheet("background-color: #fff;")
        seg_layout.addWidget(self.seg_label)
        splitter.addWidget(seg_frame)
        
        right_layout.addWidget(splitter)
        
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel)
        
        self.current_image_path = None
    
    def style_green_button(self, button):
        button.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        button.setStyleSheet("""
            QPushButton {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #66bb6a, stop:1 #43a047);
                color: white;
                border: none;
                border-radius: 6px;
                padding: 10px 20px;
                min-height: 40px;
            }
            QPushButton:hover {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #81c784, stop:1 #66bb6a);
            }
            QPushButton:pressed {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #388e3c, stop:1 #2e7d32);
            }
            QPushButton:disabled {
                background-color: #a5d6a7;
                color: #999;
            }
        """)
    
    def load_yolo_model(self):
        default_path = "runs/detect/runs/train/yolov8_crack_spall/weights/best.pt"
        if os.path.exists(default_path):
            path = default_path
        else:
            path, _ = QFileDialog.getOpenFileName(self, "选择YOLO模型", "", "模型文件 (*.pt)")
        
        if path:
            try:
                self.yolo_model = YOLO(path)
                self.yolo_status.setText(f"YOLO模型: {os.path.basename(path)}")
                self.yolo_status.setStyleSheet("color: #2d5a27;")
                self.update_detect_button()
            except Exception as e:
                self.info_text.append(f"加载YOLO模型失败: {str(e)}")
    
    def load_unet_model(self):
        default_path = "weights/unet/best_unet.pth"
        if os.path.exists(default_path):
            path = default_path
        else:
            path, _ = QFileDialog.getOpenFileName(self, "选择UNet模型", "", "模型文件 (*.pth)")
        
        if path:
            try:
                self.unet_model, loaded_device, info = load_unet_checkpoint(path, device=self.device)
                self.device = str(loaded_device)
                self.unet_status.setText(
                    f"UNet模型: {os.path.basename(path)} ({info['architecture']})"
                )
                self.unet_status.setStyleSheet("color: #2d5a27;")
                self.update_detect_button()
            except Exception as e:
                self.unet_model = None
                self.info_text.append(f"加载UNet模型失败: {str(e)}")
    
    def load_both_models(self):
        self.load_yolo_model()
        self.load_unet_model()
    
    def update_detect_button(self):
        if self.yolo_model is not None and self.current_image_path is not None:
            self.detect_button.setEnabled(True)
        else:
            self.detect_button.setEnabled(False)
    
    def select_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)")
        if path:
            self.current_image_path = path
            self.image_path_label.setText(os.path.basename(path))
            self.image_path_label.setStyleSheet("color: #2d5a27;")
            
            img = cv2.imread(path)
            if img is not None:
                self.display_image(img, self.original_label)
                self.detect_label.clear()
                self.seg_label.clear()
                self.info_text.clear()
            
            self.update_detect_button()
    
    def display_image(self, img, label):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        q_image = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(q_image)
        pixmap = pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(pixmap)
    
    def start_detection(self):
        if self.yolo_model is None or self.current_image_path is None:
            return
        
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.detect_button.setEnabled(False)
        self.info_text.clear()
        
        self.detection_thread = DetectionThread(
            self.current_image_path,
            self.yolo_model,
            self.unet_model,
            self.device
        )
        self.detection_thread.progress_updated.connect(self.update_progress)
        self.detection_thread.detection_finished.connect(self.on_detection_finished)
        self.detection_thread.error_occurred.connect(self.on_error)
        self.detection_thread.start()
    
    def update_progress(self, value):
        self.progress_bar.setValue(value)
    
    def on_detection_finished(self, detect_img, seg_img, image_path):
        self.display_image(detect_img, self.detect_label)
        self.display_image(seg_img, self.seg_label)
        
        self.info_text.append(f"图片: {os.path.basename(image_path)}")
        self.info_text.append(f"检测完成！")
        self.info_text.append(f"设备: {self.device.upper()}")
        
        if self.unet_model is not None:
            self.info_text.append("已使用 UNet 进行裂缝分割")
        else:
            self.info_text.append("未加载 UNet 模型，仅显示原始图像")
        
        self.progress_bar.setVisible(False)
        self.detect_button.setEnabled(True)
    
    def on_error(self, error_msg):
        self.info_text.append(f"错误: {error_msg}")
        self.progress_bar.setVisible(False)
        self.detect_button.setEnabled(True)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(255, 255, 255))
    app.setPalette(palette)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())
