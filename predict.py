import sys
import os
import importlib.util
import warnings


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

import cv2
import torch
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from ultralytics import YOLO
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from collections import defaultdict
from segmentation_algorithms import (
    analyze_boxes_by_class,
    analyze_masks_by_class,
    load_unet_checkpoint,
    segment_yolo_rois,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "KaiTi", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore", message=r"Glyph .* missing from font.*")
warnings.filterwarnings("ignore", message=r"No artists with labels found.*")


class DetectionThread(QThread):
    """检测线程，同时运行YOLO和UNet"""
    frame_processed = pyqtSignal(np.ndarray, dict, object)
    finished = pyqtSignal()

    def __init__(self, yolo_model, unet_model, source, conf_threshold=0.25, unet_threshold=0.5):
        super().__init__()
        self.yolo_model = yolo_model
        self.unet_model = unet_model
        self.source = source
        self.conf_threshold = conf_threshold
        self.unet_threshold = unet_threshold
        self.is_running = True
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        if self.unet_model:
            self.unet_model.to(self.device)
            self.unet_model.eval()

    def apply_unet(self, frame, yolo_results=None):
        """应用ROI自适应UNet进行语义分割"""
        if self.unet_model is None:
            return frame, None

        if yolo_results is None:
            yolo_results = self.yolo_model(frame, conf=self.conf_threshold)

        boxes = yolo_results[0].boxes
        overlay, mask, roi_infos = segment_yolo_rois(
            frame,
            boxes,
            self.unet_model,
            self.device,
            base_threshold=self.unet_threshold,
            class_names=getattr(self.yolo_model, 'names', None),
        )
        return overlay, {
            "mask": mask,
            "roi_infos": roi_infos,
            "boxes": boxes,
            "class_names": getattr(self.yolo_model, 'names', None),
        }

    def run(self):
        cap = cv2.VideoCapture(self.source)
        frame_count = 0

        while self.is_running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # YOLO检测
            yolo_results = self.yolo_model(frame, conf=self.conf_threshold)
            yolo_frame = yolo_results[0].plot()

            # 统计YOLO检测结果
            stats = {}
            boxes = yolo_results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    cls_id = int(box.cls[0])
                    cls_name = self.yolo_model.names[cls_id]
                    stats[cls_name] = stats.get(cls_name, 0) + 1

            # UNet分割
            measurement_data = {
                "boxes": boxes,
                "class_names": getattr(self.yolo_model, 'names', None),
            }
            if self.unet_model:
                yolo_frame, measurement_data = self.apply_unet(frame, yolo_results)

            self.frame_processed.emit(yolo_frame, stats, measurement_data)

            frame_count += 1
            self.msleep(30)

        cap.release()
        self.finished.emit()

    def stop(self):
        self.is_running = False


class StatisticsWidget(QWidget):
    """统计可视化组件"""

    def __init__(self):
        super().__init__()
        self.detection_history = defaultdict(list)
        self.total_counts = defaultdict(int)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        self.tab_widget = QTabWidget()

        # 裂缝尺寸测量标签页
        self.measurement_tab = QWidget()
        self.setup_measurement_tab()
        self.tab_widget.addTab(self.measurement_tab, "尺寸测量")

        # YOLO统计标签页
        self.yolo_tab = QWidget()
        self.setup_yolo_tab()
        self.tab_widget.addTab(self.yolo_tab, "YOLO统计")

        # 历史趋势标签页
        self.history_tab = QWidget()
        self.setup_history_tab()
        self.tab_widget.addTab(self.history_tab, "历史趋势")

        # 类别分布标签页
        self.distribution_tab = QWidget()
        self.setup_distribution_tab()
        self.tab_widget.addTab(self.distribution_tab, "类别分布")

        layout.addWidget(self.tab_widget)
        self.setLayout(layout)

    def setup_yolo_tab(self):
        layout = QVBoxLayout()

        self.stats_table = QTableWidget()
        self.stats_table.setColumnCount(2)
        self.stats_table.setHorizontalHeaderLabels(["墙面病害类型", "检测数量"])
        self.stats_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(QLabel("YOLO目标检测统计:"))
        layout.addWidget(self.stats_table)

        self.total_label = QLabel("总检测数: 0")
        self.total_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #2E7D32;")
        layout.addWidget(self.total_label)

        self.yolo_tab.setLayout(layout)

    def setup_history_tab(self):
        layout = QVBoxLayout()

        self.history_figure = plt.Figure(figsize=(8, 4), dpi=100)
        self.history_canvas = FigureCanvas(self.history_figure)
        self.history_ax = self.history_figure.add_subplot(111)

        layout.addWidget(QLabel("检测数量历史趋势:"))
        layout.addWidget(self.history_canvas)

        self.history_tab.setLayout(layout)

    def setup_distribution_tab(self):
        layout = QVBoxLayout()

        self.pie_figure = plt.Figure(figsize=(6, 6), dpi=100)
        self.pie_canvas = FigureCanvas(self.pie_figure)
        self.pie_ax = self.pie_figure.add_subplot(111)

        layout.addWidget(QLabel("墙面病害类型分布:"))
        layout.addWidget(self.pie_canvas)

        self.distribution_tab.setLayout(layout)

    def setup_measurement_tab(self):
        layout = QVBoxLayout()

        self.measurement_table = QTableWidget()
        self.measurement_table.setColumnCount(7)
        self.measurement_table.setHorizontalHeaderLabels(["类型", "来源", "区域数", "总长度", "最大宽度", "平均宽度", "面积"])
        self.measurement_table.horizontalHeader().setStretchLastSection(True)

        self.measurement_note = QLabel("暂无分割结果")
        self.measurement_note.setStyleSheet("font-size: 12px; color: #666;")

        layout.addWidget(QLabel("基于UNet分割结果的各类型尺寸:"))
        layout.addWidget(self.measurement_table)
        layout.addWidget(self.measurement_note)

        self.measurement_tab.setLayout(layout)
        self.update_measurements(None)

    def update_stats(self, current_stats):
        """更新统计"""
        self.stats_table.setRowCount(len(current_stats))
        for i, (cls_name, count) in enumerate(current_stats.items()):
            self.stats_table.setItem(i, 0, QTableWidgetItem(cls_name))
            self.stats_table.setItem(i, 1, QTableWidgetItem(str(count)))

        for cls_name, count in current_stats.items():
            self.total_counts[cls_name] += count

        total = sum(self.total_counts.values())
        self.total_label.setText(f"总检测数: {total}")

        self.update_history_chart(current_stats)
        self.update_pie_chart()

    def update_measurements(self, class_metrics):
        """更新各类型几何尺寸测量结果"""
        def fmt_mm(value):
            if value == 0:
                return "0.00 mm"
            if abs(value) < 0.01:
                return f"{value:.6f} mm"
            if abs(value) < 1:
                return f"{value:.4f} mm"
            return f"{value:.2f} mm"

        def fmt_mm2(value):
            if value == 0:
                return "0.00 mm²"
            if abs(value) < 0.01:
                return f"{value:.6f} mm²"
            if abs(value) < 1:
                return f"{value:.4f} mm²"
            return f"{value:.2f} mm²"

        valid_metrics = [
            item for item in (class_metrics or [])
            if item and item.get("area_px", 0) > 0
        ]

        if valid_metrics:
            self.measurement_note.setText(
                f"当前比例尺: {valid_metrics[0]['mm_per_pixel']:.6f} mm/px；"
                "UNet有有效分割时用骨架/距离变换计算；否则用YOLO检测框估算。"
            )
            self.tab_widget.setCurrentWidget(self.measurement_tab)
        else:
            self.measurement_note.setText("暂无有效分割结果；请加载UNet并勾选显示分割结果。")

        self.measurement_table.setRowCount(len(valid_metrics))
        for row, metrics in enumerate(valid_metrics):
            self.measurement_table.setItem(row, 0, QTableWidgetItem(str(metrics.get("class_name", "unknown"))))
            self.measurement_table.setItem(row, 1, QTableWidgetItem(str(metrics.get("measurement_source", "未知"))))
            self.measurement_table.setItem(row, 2, QTableWidgetItem(str(metrics["component_count"])))
            self.measurement_table.setItem(row, 3, QTableWidgetItem(fmt_mm(metrics["length_mm"])))
            self.measurement_table.setItem(row, 4, QTableWidgetItem(fmt_mm(metrics["max_width_mm"])))
            self.measurement_table.setItem(row, 5, QTableWidgetItem(fmt_mm(metrics["mean_width_mm"])))
            self.measurement_table.setItem(row, 6, QTableWidgetItem(fmt_mm2(metrics["area_mm2"])))

    def update_history_chart(self, current_stats):
        for cls_name, count in current_stats.items():
            self.detection_history[cls_name].append(count)

        self.history_ax.clear()
        has_history = False
        for cls_name, history in self.detection_history.items():
            if len(history) > 0:
                self.history_ax.plot(history, label=cls_name, marker='o')
                has_history = True

        self.history_ax.set_xlabel('检测次数')
        self.history_ax.set_ylabel('检测数量')
        self.history_ax.set_title('各类墙面病害检测趋势')
        if has_history:
            self.history_ax.legend()
        self.history_ax.grid(True, alpha=0.3)
        self.history_canvas.draw()

    def update_pie_chart(self):
        self.pie_ax.clear()

        labels = [k for k, v in self.total_counts.items() if v > 0]
        sizes = [v for v in self.total_counts.values() if v > 0]

        if sizes:
            colors = ['#66BB6A', '#4CAF50', '#43A047', '#388E3C', '#2E7D32']
            self.pie_ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors[:len(labels)])
            self.pie_ax.set_title('墙面病害类型分布')
        else:
            self.pie_ax.text(0.5, 0.5, '暂无数据', ha='center', va='center')

        self.pie_canvas.draw()

    def reset(self):
        self.detection_history.clear()
        self.total_counts.clear()
        self.stats_table.setRowCount(0)
        self.total_label.setText("总检测数: 0")
        self.update_measurements(None)
        self.update_history_chart({})
        self.update_pie_chart()


class ModelManager:
    """模型管理器"""

    def __init__(self):
        self.yolo_model = None
        self.unet_model = None
        self.yolo_loaded = False
        self.unet_loaded = False
        self.unet_n_classes = 1  # 默认为1（二分类）

    def load_yolo(self, model_path):
        """加载YOLO模型"""
        try:
            self.yolo_model = YOLO(model_path)
            self.yolo_loaded = True
            return True, "YOLO模型加载成功"
        except Exception as e:
            self.yolo_loaded = False
            return False, f"YOLO模型加载失败: {str(e)}"

    def load_unet(self, model_path, n_classes=1):
        """加载UNet模型，自动检测模型输出通道数"""
        try:
            self.unet_model, _, info = load_unet_checkpoint(model_path, n_classes=n_classes)
            self.unet_loaded = True
            self.unet_n_classes = info['n_classes']
            return True, f"UNet模型加载成功 ({info['architecture']}, 输出通道数: {info['n_classes']})"
        except Exception as e:
            self.unet_model = None
            self.unet_loaded = False
            return False, f"UNet模型加载失败: {str(e)}"


class YOLOGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model_manager = ModelManager()
        self.detection_thread = None
        self.is_camera_active = False
        self.current_frame = None
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("YOLOv8 + UNet 墙面病害检测系统")
        self.setGeometry(100, 100, 1600, 900)

        # 设置绿色主题样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #F1F8E9;
            }
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 8px 15px;
                border-radius: 5px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45A049;
            }
            QPushButton:pressed {
                background-color: #3D8B40;
            }
            QPushButton:disabled {
                background-color: #A5D6A7;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #4CAF50;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QLabel {
                color: #2E3B1F;
            }
            QTabWidget::pane {
                border: 1px solid #4CAF50;
                border-radius: 5px;
            }
            QTabBar::tab {
                background-color: #C8E6C9;
                padding: 8px 15px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #4CAF50;
                color: white;
            }
            QCheckBox {
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
            }
            QScrollArea {
                border: none;
                background-color: transparent;
            }
            QScrollArea > QWidget > QWidget {
                background-color: #F1F8E9;
            }
        """)

        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # 左侧控制面板，内容较多时允许上下滚动
        left_panel = self.create_control_panel()
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setMinimumWidth(380)
        left_scroll.setWidget(left_panel)
        main_layout.addWidget(left_scroll, 1)

        # 右侧显示区域
        right_panel = self.create_display_panel()
        main_layout.addWidget(right_panel, 3)

    def create_control_panel(self):
        """创建控制面板"""
        panel = QWidget()
        layout = QVBoxLayout()
        layout.setSpacing(15)

        # YOLO模型组
        yolo_group = QGroupBox("YOLO目标检测模型")
        yolo_layout = QVBoxLayout()

        self.yolo_status_label = QLabel("未加载")
        self.yolo_status_label.setStyleSheet("color: #FF5722;")

        load_yolo_btn = QPushButton("加载YOLO模型")
        load_yolo_btn.clicked.connect(self.load_yolo_model)
        yolo_layout.addWidget(load_yolo_btn)
        yolo_layout.addWidget(self.yolo_status_label)
        yolo_group.setLayout(yolo_layout)
        layout.addWidget(yolo_group)

        # UNet分割模型组
        unet_group = QGroupBox("UNet语义分割模型")
        unet_layout = QVBoxLayout()

        self.unet_status_label = QLabel("未加载")
        self.unet_status_label.setStyleSheet("color: #FF5722;")

        load_unet_btn = QPushButton("加载UNet模型")
        load_unet_btn.clicked.connect(self.load_unet_model)
        unet_layout.addWidget(load_unet_btn)
        unet_layout.addWidget(self.unet_status_label)

        # UNet信息显示
        self.unet_info_label = QLabel("")
        self.unet_info_label.setStyleSheet("color: #666; font-size: 10px;")
        unet_layout.addWidget(self.unet_info_label)

        unet_group.setLayout(unet_layout)
        layout.addWidget(unet_group)

        # 输入源组
        source_group = QGroupBox("输入源")
        source_layout = QVBoxLayout()

        self.image_btn = QPushButton("上传图片")
        self.image_btn.clicked.connect(self.load_image)
        self.image_btn.setEnabled(False)
        source_layout.addWidget(self.image_btn)

        self.video_btn = QPushButton("上传视频")
        self.video_btn.clicked.connect(self.load_video)
        self.video_btn.setEnabled(False)
        source_layout.addWidget(self.video_btn)

        self.camera_btn = QPushButton("打开摄像头")
        self.camera_btn.clicked.connect(self.toggle_camera)
        self.camera_btn.setEnabled(False)
        source_layout.addWidget(self.camera_btn)

        source_group.setLayout(source_layout)
        layout.addWidget(source_group)

        # 检测设置组
        settings_group = QGroupBox("检测设置")
        settings_layout = QVBoxLayout()

        # YOLO置信度
        settings_layout.addWidget(QLabel("YOLO置信度阈值:"))
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(0, 100)
        self.conf_slider.setValue(25)
        self.conf_slider.valueChanged.connect(self.update_conf_threshold)
        self.conf_label = QLabel("0.25")
        settings_layout.addWidget(self.conf_slider)
        settings_layout.addWidget(self.conf_label)

        # UNet阈值
        settings_layout.addWidget(QLabel("UNet分割阈值:"))
        self.unet_threshold_slider = QSlider(Qt.Horizontal)
        self.unet_threshold_slider.setRange(0, 100)
        self.unet_threshold_slider.setValue(50)
        self.unet_threshold_slider.valueChanged.connect(self.update_unet_threshold)
        self.unet_threshold_label = QLabel("0.50")
        settings_layout.addWidget(self.unet_threshold_slider)
        settings_layout.addWidget(self.unet_threshold_label)

        # 显示选项
        self.show_unet_cb = QCheckBox("显示UNet分割结果")
        self.show_unet_cb.setChecked(True)
        settings_layout.addWidget(self.show_unet_cb)

        settings_layout.addWidget(QLabel("物理比例尺(mm/像素):"))
        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.0001, 1000.0)
        self.scale_spin.setDecimals(4)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(1.0)
        self.scale_spin.setSuffix(" mm/px")
        settings_layout.addWidget(self.scale_spin)

        self.measurement_summary_label = QLabel("裂缝尺寸: 暂无分割结果")
        self.measurement_summary_label.setWordWrap(True)
        self.measurement_summary_label.setStyleSheet(
            "font-size: 12px; color: #1B5E20; font-weight: bold; padding-top: 6px;"
        )
        settings_layout.addWidget(self.measurement_summary_label)

        settings_group.setLayout(settings_layout)
        layout.addWidget(settings_group)

        # 统计可视化
        self.stats_widget = StatisticsWidget()
        layout.addWidget(self.stats_widget)

        # 重置按钮
        reset_btn = QPushButton("重置统计")
        reset_btn.clicked.connect(self.reset_statistics)
        layout.addWidget(reset_btn)

        layout.addStretch()
        panel.setLayout(layout)
        return panel

    def create_display_panel(self):
        """创建显示面板"""
        panel = QWidget()
        layout = QVBoxLayout()

        # 视频显示区域
        self.video_label = QLabel()
        self.video_label.setMinimumSize(900, 600)
        self.video_label.setStyleSheet("border: 2px solid #4CAF50; background-color: #000000;")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setText("等待加载模型...")
        layout.addWidget(self.video_label)

        # 控制按钮
        control_layout = QHBoxLayout()
        self.stop_btn = QPushButton("停止")
        self.stop_btn.clicked.connect(self.stop_detection)
        self.stop_btn.setEnabled(False)
        self.save_btn = QPushButton("保存结果")
        self.save_btn.clicked.connect(self.save_result)
        self.save_btn.setEnabled(False)
        control_layout.addStretch()
        control_layout.addWidget(self.stop_btn)
        control_layout.addWidget(self.save_btn)
        control_layout.addStretch()
        layout.addLayout(control_layout)

        panel.setLayout(layout)
        return panel

    def load_yolo_model(self):
        """加载YOLO模型"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择YOLO模型文件", "", "PyTorch模型 (*.pt);;所有文件 (*)"
        )
        if file_path:
            success, message = self.model_manager.load_yolo(file_path)
            if success:
                self.yolo_status_label.setText(f"✓ 已加载: {os.path.basename(file_path)}")
                self.yolo_status_label.setStyleSheet("color: #4CAF50; font-weight: bold;")
            else:
                self.yolo_status_label.setText("✗ 加载失败")
                self.yolo_status_label.setStyleSheet("color: #FF5722;")
                QMessageBox.critical(self, "错误", message)

            self.check_models_ready()

    def load_unet_model(self):
        """加载UNet模型"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择UNet模型文件", "", "PyTorch模型 (*.pth);;所有文件 (*)"
        )
        if file_path:
            success, message = self.model_manager.load_unet(file_path)
            if success:
                self.unet_status_label.setText(f"✓ 已加载: {os.path.basename(file_path)}")
                self.unet_status_label.setStyleSheet("color: #4CAF50; font-weight: bold;")
                self.unet_info_label.setText(f"ℹ️ {message}")
            else:
                self.unet_status_label.setText("✗ 加载失败")
                self.unet_status_label.setStyleSheet("color: #FF5722;")
                QMessageBox.critical(self, "错误", message)

            self.check_models_ready()

    def check_models_ready(self):
        """检查模型是否就绪"""
        yolo_ready = self.model_manager.yolo_loaded

        self.image_btn.setEnabled(yolo_ready)
        self.video_btn.setEnabled(yolo_ready)
        self.camera_btn.setEnabled(yolo_ready)

        if yolo_ready:
            QMessageBox.information(self, "就绪", "YOLO模型加载完成，可以开始检测！")

    def update_conf_threshold(self, value):
        """更新YOLO置信度阈值"""
        conf = value / 100.0
        self.conf_label.setText(f"{conf:.2f}")

    def update_unet_threshold(self, value):
        """更新UNet分割阈值"""
        threshold = value / 100.0
        self.unet_threshold_label.setText(f"{threshold:.2f}")

    def get_mm_per_pixel(self):
        return float(self.scale_spin.value())

    def build_measurement_metrics(self, measurement_data):
        if measurement_data is None:
            return []

        if measurement_data.get("mask") is not None and measurement_data.get("roi_infos"):
            class_metrics = analyze_masks_by_class(
                measurement_data["mask"],
                measurement_data["roi_infos"],
                mm_per_pixel=self.get_mm_per_pixel(),
            )
            if any(item.get("area_px", 0) > 0 for item in class_metrics):
                return class_metrics

        return analyze_boxes_by_class(
            measurement_data.get("boxes"),
            class_names=measurement_data.get("class_names"),
            mm_per_pixel=self.get_mm_per_pixel(),
        )

    def update_measurement_summary(self, class_metrics):
        def fmt_short(value):
            if value == 0:
                return "0.00"
            if abs(value) < 0.01:
                return f"{value:.6f}"
            if abs(value) < 1:
                return f"{value:.4f}"
            return f"{value:.2f}"

        valid_metrics = [
            item for item in (class_metrics or [])
            if item and item.get("area_px", 0) > 0
        ]
        if valid_metrics:
            parts = []
            for metrics in valid_metrics:
                parts.append(
                    "{name}: 区域{count}, 长{length}mm, 宽{max_width}mm".format(
                        name=metrics.get("class_name", "unknown"),
                        count=metrics["component_count"],
                        length=fmt_short(metrics["length_mm"]),
                        max_width=fmt_short(metrics["max_width_mm"]),
                    )
                )
            source = valid_metrics[0].get("measurement_source", "")
            prefix = f"尺寸({source}): " if source else "尺寸: "
            self.measurement_summary_label.setText(prefix + " | ".join(parts))
        else:
            self.measurement_summary_label.setText("尺寸: 暂无有效分割结果")

    def load_image(self):
        """加载图片"""
        if not self.model_manager.yolo_loaded:
            QMessageBox.warning(self, "警告", "请先加载YOLO模型！")
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)"
        )
        if file_path:
            self.stop_detection()
            self.process_image(file_path)

    def process_image(self, image_path):
        """处理图片"""
        img = cv2.imread(image_path)
        if img is None:
            QMessageBox.warning(self, "错误", "无法读取图片！")
            return

        # YOLO检测
        results = self.model_manager.yolo_model(img, conf=self.conf_slider.value() / 100.0)
        result_img = results[0].plot()

        # 统计YOLO结果
        stats = {}
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = self.model_manager.yolo_model.names[cls_id]
                stats[cls_name] = stats.get(cls_name, 0) + 1

        # UNet分割；没有UNet或分割为空时会用YOLO检测框估算尺寸
        measurement_data = {
            "boxes": boxes,
            "class_names": getattr(self.model_manager.yolo_model, 'names', None),
        }
        if self.model_manager.unet_loaded and self.show_unet_cb.isChecked():
            temp_thread = DetectionThread(
                self.model_manager.yolo_model,
                self.model_manager.unet_model,
                0,
                self.conf_slider.value() / 100.0,
                self.unet_threshold_slider.value() / 100.0
            )
            result_img, measurement_data = temp_thread.apply_unet(img, results)

        if measurement_data is not None:
            class_metrics = self.build_measurement_metrics(measurement_data)
            self.stats_widget.update_measurements(class_metrics)
            self.update_measurement_summary(class_metrics)
        else:
            self.stats_widget.update_measurements(None)
            self.update_measurement_summary(None)

        # 显示结果
        self.display_image(result_img)
        self.stats_widget.update_stats(stats)
        self.current_result = result_img

    def load_video(self):
        """加载视频"""
        if not self.model_manager.yolo_loaded:
            QMessageBox.warning(self, "警告", "请先加载YOLO模型！")
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov *.mkv)"
        )
        if file_path:
            self.start_detection(file_path)

    def toggle_camera(self):
        """切换摄像头"""
        if not self.model_manager.yolo_loaded:
            QMessageBox.warning(self, "警告", "请先加载YOLO模型！")
            return

        if self.is_camera_active:
            self.stop_detection()
        else:
            self.start_detection(0)

    def start_detection(self, source):
        """开始检测"""
        self.stop_detection()

        unet_model = self.model_manager.unet_model if self.show_unet_cb.isChecked() else None

        self.detection_thread = DetectionThread(
            self.model_manager.yolo_model,
            unet_model,
            source,
            self.conf_slider.value() / 100.0,
            self.unet_threshold_slider.value() / 100.0
        )
        self.detection_thread.frame_processed.connect(self.update_frame)
        self.detection_thread.finished.connect(self.detection_finished)
        self.detection_thread.start()

        self.is_camera_active = (source == 0)
        self.stop_btn.setEnabled(True)
        self.save_btn.setEnabled(True)

    def update_frame(self, frame, stats, measurement_data):
        """更新帧显示"""
        self.display_image(frame)
        if stats:
            self.stats_widget.update_stats(stats)
        if measurement_data is not None:
            class_metrics = self.build_measurement_metrics(measurement_data)
            self.stats_widget.update_measurements(class_metrics)
            self.update_measurement_summary(class_metrics)
        else:
            self.stats_widget.update_measurements(None)
            self.update_measurement_summary(None)
        self.current_result = frame

    def display_image(self, img):
        """显示图片"""
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img.shape[:2]
        max_height = 600
        if h > max_height:
            scale = max_height / h
            new_w = int(w * scale)
            img = cv2.resize(img, (new_w, max_height))

        height, width, channel = img.shape
        bytes_per_line = 3 * width
        q_img = QImage(img.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)

        self.video_label.setPixmap(pixmap)
        self.video_label.setScaledContents(True)

    def stop_detection(self):
        """停止检测"""
        if self.detection_thread:
            self.detection_thread.stop()
            self.detection_thread.wait()
            self.detection_thread = None

        self.is_camera_active = False
        self.stop_btn.setEnabled(False)

    def detection_finished(self):
        """检测结束"""
        self.stop_btn.setEnabled(False)

    def save_result(self):
        """保存检测结果"""
        if hasattr(self, 'current_result'):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = f"runs/predict/result_{timestamp}.jpg"
            os.makedirs("runs/predict", exist_ok=True)
            cv2.imwrite(save_path, self.current_result)
            QMessageBox.information(self, "成功", f"结果已保存到: {save_path}")
        else:
            QMessageBox.warning(self, "警告", "没有可保存的结果！")

    def reset_statistics(self):
        """重置统计"""
        self.stats_widget.reset()
        self.update_measurement_summary(None)

    def closeEvent(self, event):
        """关闭事件"""
        self.stop_detection()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = YOLOGUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
