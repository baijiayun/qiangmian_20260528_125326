import os
import shutil
import yaml
import numpy as np
import cv2
from ultralytics import YOLO
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import gc
from torch.cuda.amp import autocast, GradScaler
from segmentation_algorithms import (
    UNet,
    analyze_crack_mask,
    extract_mask_by_classes,
    load_unet_checkpoint,
    segment_yolo_rois,
)


# ==================== 1. GPU检查与优化 ====================
def check_gpu():
    """检查GPU可用性并优化设置"""
    if torch.cuda.is_available():
        gpu_id = 0
        gpu_name = torch.cuda.get_device_name(gpu_id)
        gpu_memory = torch.cuda.get_device_properties(gpu_id).total_memory / 1e9
        print(f"✅ GPU可用: {gpu_name}")
        print(f"✅ GPU显存: {gpu_memory:.2f} GB")

        # 设置GPU优化选项
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

        return True, gpu_memory
    else:
        print("⚠️ GPU不可用，使用CPU训练（速度较慢）")
        print("提示: 如需使用GPU，请确保:")
        print(
            "  1. 已安装CUDA版本的PyTorch: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
        print("  2. NVIDIA驱动程序已正确安装")
        return False, 0


def clear_gpu_memory():
    """清理GPU显存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gc.collect()


def get_optimal_batch_size(gpu_memory_gb, model_type='yolo'):
    """根据GPU显存自动选择最优batch size"""
    if not torch.cuda.is_available():
        return 2  # CPU模式使用较小的batch size

    if model_type == 'yolo':
        if gpu_memory_gb >= 24:
            return 32
        elif gpu_memory_gb >= 16:
            return 24
        elif gpu_memory_gb >= 12:
            return 16
        elif gpu_memory_gb >= 8:
            return 12
        elif gpu_memory_gb >= 6:
            return 8
        else:
            return 4
    else:  # unet
        if gpu_memory_gb >= 24:
            return 16
        elif gpu_memory_gb >= 16:
            return 12
        elif gpu_memory_gb >= 12:
            return 8
        elif gpu_memory_gb >= 8:
            return 6
        elif gpu_memory_gb >= 6:
            return 4
        else:
            return 2


# ==================== 2. YOLO数据集检查 ====================
def check_dataset_integrity():
    """检查数据集完整性和标注文件"""
    print("\n=== 检查YOLO数据集完整性 ===")

    train_image_dir = 'raw_data/train/images'
    train_label_dir = 'raw_data/train/labels'
    val_image_dir = 'raw_data/val/images'
    val_label_dir = 'raw_data/val/labels'

    issues = []

    for img_dir, label_dir, split in [(train_image_dir, train_label_dir, 'train'),
                                      (val_image_dir, val_label_dir, 'val')]:
        if not os.path.exists(img_dir):
            issues.append(f"{split}: 图像目录不存在 {img_dir}")
            continue

        images = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        labels = [f for f in os.listdir(label_dir) if f.endswith('.txt')] if os.path.exists(label_dir) else []

        print(f"\n{split}集:")
        print(f"  图像数量: {len(images)}")
        print(f"  标签数量: {len(labels)}")

        if len(labels) == 0:
            issues.append(f"{split}: 没有找到标注文件")
            continue

        valid_labels_count = 0
        class_counts = {0: 0, 1: 0}

        for label_file in labels:
            label_path = os.path.join(label_dir, label_file)
            try:
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            if class_id in [0, 1]:
                                coords = [float(x) for x in parts[1:5]]
                                if all(0 <= c <= 1 for c in coords):
                                    valid_labels_count += 1
                                    class_counts[class_id] += 1
                                    break
            except Exception as e:
                print(f"  读取标注文件失败 {label_file}: {e}")

        if valid_labels_count == 0:
            issues.append(f"{split}: 所有标注文件都是空的或格式不正确")
        else:
            print(f"  有效标注文件数: {valid_labels_count}")
            print(f"  类别统计 - crack(0): {class_counts[0]}, spall(1): {class_counts[1]}")

    if issues:
        print("\n⚠️ 发现问题:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    else:
        print("\n✅ YOLO数据集检查通过！")
        return True


def create_dataset_yaml():
    """创建或更新dataset.yaml文件（支持2个类别）"""
    config = {
        'path': './raw_data',
        'train': 'train/images',
        'val': 'val/images',
        'nc': 2,
        'names': ['crack', 'spall']
    }

    os.makedirs('config', exist_ok=True)
    with open('config/dataset.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

    print("✅ dataset.yaml 创建成功！")
    print(f"配置文件内容: {config}")


def download_yolo8_weights():
    """下载YOLOv8预训练权重"""
    weights_path = 'weights/yolov8n.pt'
    local_path = 'yolov8n.pt'

    os.makedirs('weights', exist_ok=True)

    def is_valid_weight(path):
        try:
            YOLO(path)
            return True
        except Exception:
            return False

    if os.path.exists(weights_path):
        if is_valid_weight(weights_path):
            print(f"✅ 权重文件已存在: {weights_path}")
            return weights_path
        print(f"⚠️ 权重文件损坏，已移除: {weights_path}")
        os.remove(weights_path)

    if os.path.exists(local_path):
        if is_valid_weight(local_path):
            shutil.copy2(local_path, weights_path)
            print(f"✅ 已复制YOLOv8权重到: {weights_path}")
            return weights_path
        bad_path = f"{local_path}.corrupt"
        if os.path.exists(bad_path):
            os.remove(bad_path)
        os.rename(local_path, bad_path)
        print(f"⚠️ 检测到损坏的YOLOv8权重，已重命名为: {bad_path}")

    print(f"⚠️ 未找到权重文件 {weights_path}")
    print("正在下载YOLOv8预训练权重...")

    try:
        model = YOLO('yolov8n.pt')
        model.save(weights_path)
        print(f"✅ 权重下载完成，已保存到 {weights_path}")
        return weights_path
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return None


def train_yolo_model():
    """训练YOLOv8模型用于裂缝和剥落检测（GPU优化版）"""
    print("\n=== 开始YOLOv8训练 ===")

    required_dirs = [
        'raw_data/train/images', 'raw_data/val/images',
        'raw_data/train/labels', 'raw_data/val/labels', 'weights'
    ]

    for dir_path in required_dirs:
        os.makedirs(dir_path, exist_ok=True)

    if not check_dataset_integrity():
        print("❌ 数据集检查失败")
        return None

    weights_path = download_yolo8_weights()
    if weights_path is None:
        return None

    gpu_available, gpu_memory = check_gpu()

    # 自动选择batch size
    batch_size = get_optimal_batch_size(gpu_memory, 'yolo')
    print(f"\n根据配置自动设置batch size: {batch_size}")

    # 设置workers数量
    num_workers = 4 if gpu_available else 0

    model = YOLO(weights_path)

    train_params = {
        'data': 'config/dataset.yaml',
        'epochs': 100,
        'imgsz': 640,
        'batch': batch_size,
        'workers': num_workers,
        'device': 0 if gpu_available else 'cpu',
        'patience': 50,
        'save': True,
        'save_period': 10,
        'pretrained': True,
        'optimizer': 'AdamW',
        'lr0': 0.001,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'verbose': True,
        'seed': 42,
        'project': 'runs/train',
        'name': 'yolov8_crack_spall',
        'exist_ok': True,
        'resume': False,
        'amp': True if gpu_available else False,  # 只在GPU时启用混合精度
        'plots': True,
        'cos_lr': True,
    }

    print("\n开始YOLOv8训练...")
    print(f"训练配置: batch_size={batch_size}, workers={num_workers}, amp={train_params['amp']}")

    try:
        results = model.train(**train_params)
        print("\n✅ YOLOv8训练完成！")

        # 清理显存
        clear_gpu_memory()

        return results
    except Exception as e:
        print(f"\n❌ 训练失败: {e}")
        return None


# ==================== 3. U-Net图像分割模块 ====================
class CrackSegmentationDataset(Dataset):
    """裂缝分割数据集类"""

    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_paths = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir)
                                   if f.endswith(('.jpg', '.png', '.jpeg'))])
        self.mask_paths = []
        for img_path in self.image_paths:
            img_name = os.path.basename(img_path)
            mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
            mask_path = os.path.join(mask_dir, mask_name)
            if not os.path.exists(mask_path):
                base_name = os.path.splitext(img_name)[0]
                mask_path = os.path.join(mask_dir, f"{base_name}.png")
            if os.path.exists(mask_path):
                self.mask_paths.append(mask_path)
            else:
                print(f"警告: 未找到 {img_name} 对应的mask文件")
                self.mask_paths.append(None)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        if image is None:
            raise ValueError(f"无法读取图像: {self.image_paths[idx]}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.mask_paths[idx] is not None and os.path.exists(self.mask_paths[idx]):
            mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
            else:
                mask = (mask > 127).astype(np.float32)
        else:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)

        if mask.shape != (image.shape[0], image.shape[1]):
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
            mask = (mask > 0.5).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        mask = mask.unsqueeze(0)
        return image, mask


def train_unet_model(data_dir='seg_data', epochs=50, batch_size=None, lr=1e-4):
    """训练U-Net裂缝分割模型（修复警告版）"""
    print("\n=== 开始U-Net裂缝分割训练 ===")

    train_image_dir = os.path.join(data_dir, 'train/images')
    train_mask_dir = os.path.join(data_dir, 'train/masks')
    val_image_dir = os.path.join(data_dir, 'val/images')
    val_mask_dir = os.path.join(data_dir, 'val/masks')

    if not os.path.exists(train_image_dir):
        print(f"⚠️ 未找到分割训练数据: {train_image_dir}")
        print("U-Net训练跳过，如需使用请准备以下数据结构：")
        print("seg_data/")
        print("├── train/")
        print("│   ├── images/    # 训练原图")
        print("│   └── masks/     # 训练标注（二值图）")
        print("└── val/")
        print("    ├── images/    # 验证原图")
        print("    └── masks/     # 验证标注（二值图）")
        return None

    train_images = [f for f in os.listdir(train_image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    if len(train_images) == 0:
        print(f"❌ 训练图像目录为空: {train_image_dir}")
        return None

    gpu_available, gpu_memory = check_gpu()

    if batch_size is None:
        batch_size = get_optimal_batch_size(gpu_memory, 'unet')

    num_workers = 4 if gpu_available else 0

    # 修复警告：使用 Affine 替代 ShiftScaleRotate
    train_transform = A.Compose([
        A.Resize(512, 512),
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(scale=(0.95, 1.05), translate_percent=(-0.05, 0.05),
                 rotate=(-15, 15), p=0.5),  # 替代 ShiftScaleRotate
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    val_transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    train_dataset = CrackSegmentationDataset(train_image_dir, train_mask_dir, train_transform)
    val_dataset = CrackSegmentationDataset(val_image_dir, val_mask_dir, val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if gpu_available else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if gpu_available else False
    )

    device = torch.device('cuda' if gpu_available else 'cpu')
    model = UNet(n_channels=3, n_classes=1).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    # 只在GPU时启用混合精度
    scaler = GradScaler() if gpu_available else None

    os.makedirs('weights/unet', exist_ok=True)
    best_val_loss = float('inf')

    print(f"\n训练配置:")
    print(f"  训练样本数: {len(train_dataset)}")
    print(f"  验证样本数: {len(val_dataset)}")
    print(f"  设备: {device}")
    print(f"  Batch size: {batch_size}")
    print(f"  Workers: {num_workers}")
    print(f"  混合精度训练: {scaler is not None}")
    print("  U-Net结构: CA注意力 + 多尺度融合模块")

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs}')

        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if masks.dim() == 5:
                masks = masks.squeeze(-1)

            optimizer.zero_grad()

            if scaler:
                with autocast():
                    outputs = model(images)
                    if outputs.shape != masks.shape:
                        masks = masks.view(outputs.shape)
                    loss = criterion(outputs, masks)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                if outputs.shape != masks.shape:
                    masks = masks.view(outputs.shape)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

            if gpu_available and batch_idx % 100 == 0:
                clear_gpu_memory()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                if masks.dim() == 5:
                    masks = masks.squeeze(-1)

                if scaler:
                    with autocast():
                        outputs = model(images)
                        if outputs.shape != masks.shape:
                            masks = masks.view(outputs.shape)
                        loss = criterion(outputs, masks)
                else:
                    outputs = model(images)
                    if outputs.shape != masks.shape:
                        masks = masks.view(outputs.shape)
                    loss = criterion(outputs, masks)

                val_loss += loss.item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch + 1}/{epochs}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, LR={optimizer.param_groups[0]['lr']:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'architecture': 'attention_unet',
                'attention': 'ca',
                'input_size': 512,
                'n_classes': 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, 'weights/unet/best_unet.pth')
            print(f"  ✓ 保存最佳模型 (Val Loss: {val_loss:.4f})")

        if gpu_available:
            clear_gpu_memory()

    print(f"\n✅ U-Net训练完成！模型保存在: weights/unet/best_unet.pth")
    return model


def load_unet_model(model_path='weights/unet/best_unet.pth'):
    """加载训练好的U-Net模型"""
    if not os.path.exists(model_path):
        print(f"未找到U-Net模型: {model_path}")
        return None, None

    try:
        model, device, info = load_unet_checkpoint(model_path)
        print(f"✅ U-Net模型已加载: {model_path} ({info['architecture']}, 输出通道={info['n_classes']})")
        return model, device
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return None, None


def detect_and_segment(image_path, yolo_model_path='runs/detect/runs/train/yolov8_crack_spall/weights/best.pt',
                       unet_model_path='weights/unet/best_unet.pth'):
    """联合推断：YOLO检测裂纹区域 + U-Net精细化分割"""
    print(f"\n=== 联合推断: {image_path} ===")

    clear_gpu_memory()

    if not os.path.exists(yolo_model_path):
        print(f"未找到YOLO模型: {yolo_model_path}")
        return None

    yolo_model = YOLO(yolo_model_path)
    gpu_available = torch.cuda.is_available()
    if gpu_available:
        yolo_model.to('cuda')

    unet_model, device = load_unet_model(unet_model_path)

    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图像: {image_path}")
        return None

    results = yolo_model(image, device='cuda' if gpu_available else 'cpu')
    detections = results[0].boxes
    detection_count = 0 if detections is None else len(detections)

    print(f"检测到 {detection_count} 个目标区域")
    if unet_model is not None and device is not None and detection_count > 0:
        seg_result, seg_mask, roi_infos = segment_yolo_rois(
            image,
            detections,
            unet_model,
            device,
            base_threshold=0.5,
            class_names=getattr(yolo_model, 'names', None),
            log_fn=print,
        )
        crack_mask = extract_mask_by_classes(seg_mask, roi_infos)
        metrics = analyze_crack_mask(crack_mask, mm_per_pixel=1.0)
        print(
            "裂缝尺寸(默认1 mm/px): 数量={count}, 总长度={length:.2f} mm, "
            "最大宽度={max_width:.2f} mm, 平均宽度={mean_width:.2f} mm".format(
                count=metrics["component_count"],
                length=metrics["length_mm"],
                max_width=metrics["max_width_mm"],
                mean_width=metrics["mean_width_mm"],
            )
        )
    else:
        seg_result = results[0].plot()

    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'seg_result_{os.path.basename(image_path)}')
    cv2.imwrite(output_path, seg_result)
    print(f"✅ 分割结果保存到: {output_path}")

    clear_gpu_memory()
    return seg_result


def batch_detect_and_segment(input_dir, output_dir='output'):
    """批量处理图像"""
    print(f"\n=== 批量处理: {input_dir} ===")

    image_files = [f for f in os.listdir(input_dir)
                   if f.endswith(('.jpg', '.png', '.jpeg'))]

    for i, img_file in enumerate(image_files):
        img_path = os.path.join(input_dir, img_file)
        print(f"\n处理进度: {i + 1}/{len(image_files)}")
        detect_and_segment(img_path)

    print(f"✅ 批量处理完成，共处理 {len(image_files)} 张图像")


def show_system_info():
    """显示系统信息"""
    print("=" * 60)
    print("墙面裂缝检测系统 (YOLOv8目标检测 + U-Net图像分割)")
    print("=" * 60)
    print("\n检测类别: crack(裂缝) 和 spall(剥落)")

    gpu_available, gpu_memory = check_gpu()

    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA版本: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")

    from ultralytics import YOLO
    print(f"Ultralytics版本: {YOLO.__version__ if hasattr(YOLO, '__version__') else 'unknown'}")

    return gpu_available, gpu_memory


# ==================== 5. 主函数 ====================
if __name__ == "__main__":
    gpu_available, gpu_memory = show_system_info()

    create_dataset_yaml()

    print("\n请选择运行模式:")
    print("1. 仅训练YOLOv8目标检测模型")
    print("2. 仅训练U-Net分割模型（需要seg_data目录）")
    print("3. 训练YOLO + U-Net（推荐，需要准备两个数据集）")
    print("4. 使用已有模型进行联合推断")

    mode = input("\n请输入选项 (1/2/3/4): ").strip()

    if mode == '1':
        train_yolo_model()
    elif mode == '2':
        train_unet_model()
    elif mode == '3':
        print("\n=== 开始完整训练流程 ===")
        train_yolo_model()
        clear_gpu_memory()
        train_unet_model()
    elif mode == '4':
        print("\n=== 联合推断模式 ===")
        test_image = input("请输入测试图像路径: ").strip()
        if os.path.exists(test_image):
            detect_and_segment(test_image)
        else:
            val_img_dir = 'raw_data/val/images'
            if os.path.exists(val_img_dir):
                images = [f for f in os.listdir(val_img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
                if images:
                    test_image = os.path.join(val_img_dir, images[0])
                    print(f"使用验证集图像: {test_image}")
                    detect_and_segment(test_image)
                else:
                    print("未找到测试图像")
            else:
                print("未找到测试图像")
    else:
        print("默认模式: 仅训练YOLO模型")
        train_yolo_model()
