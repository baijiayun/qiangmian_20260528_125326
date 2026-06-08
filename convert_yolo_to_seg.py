import os
import cv2
import numpy as np
import shutil
from pathlib import Path


def convert_yolo_polygon_to_mask(label_path, img_height, img_width, output_size=None):
    """
    将YOLO多边形标注转换为二值mask

    Args:
        label_path: YOLO标签文件路径
        img_height: 图像高度
        img_width: 图像宽度
        output_size: 输出mask尺寸 (h, w)，如果为None则使用原图尺寸
    """
    mask = np.zeros((img_height, img_width), dtype=np.uint8)

    with open(label_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 3:
            continue

        class_id = int(parts[0])
        points = [float(p) for p in parts[1:]]

        if len(points) < 6:
            continue

        num_points = len(points) // 2
        polygon_points = []
        for i in range(num_points):
            x = int(points[i * 2] * img_width)
            y = int(points[i * 2 + 1] * img_height)
            polygon_points.append([x, y])

        polygon_points = np.array(polygon_points, dtype=np.int32)
        cv2.fillPoly(mask, [polygon_points], 255)

    if output_size is not None:
        mask = cv2.resize(mask, (output_size[1], output_size[0]))

    return mask


def convert_yolo_to_seg_dataset(yolo_data_root='raw_data',
                                  seg_data_root='seg_data',
                                  output_size=(512, 512)):
    """
    将YOLO数据集转换为U-Net分割数据集

    Args:
        yolo_data_root: YOLO数据集根目录
        seg_data_root: 输出的seg_data目录
        output_size: 输出mask的尺寸 (height, width)
    """
    print("=" * 60)
    print("YOLO数据集 -> U-Net分割数据集 转换工具")
    print("=" * 60)

    splits = ['train', 'val']

    for split in splits:
        print(f"\n处理 {split} 集...")

        src_img_dir = os.path.join(yolo_data_root, split, 'images')
        src_label_dir = os.path.join(yolo_data_root, split, 'labels')
        dst_img_dir = os.path.join(seg_data_root, split, 'images')
        dst_mask_dir = os.path.join(seg_data_root, split, 'masks')

        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_mask_dir, exist_ok=True)

        if not os.path.exists(src_img_dir):
            print(f"  跳过: 不存在的图像目录 {src_img_dir}")
            continue

        image_files = [f for f in os.listdir(src_img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

        if len(image_files) == 0:
            print(f"  跳过: 没有找到图像文件")
            continue

        converted_count = 0
        skipped_count = 0

        for img_file in image_files:
            img_path = os.path.join(src_img_dir, img_file)
            img_name = os.path.splitext(img_file)[0]
            label_file = img_name + '.txt'
            label_path = os.path.join(src_label_dir, label_file)

            img = cv2.imread(img_path)
            if img is None:
                print(f"  警告: 无法读取图像 {img_path}")
                skipped_count += 1
                continue

            img_height, img_width = img.shape[:2]

            if os.path.exists(label_path):
                mask = convert_yolo_polygon_to_mask(label_path, img_height, img_width, output_size)

                resized_img = cv2.resize(img, (output_size[1], output_size[0]))
            else:
                mask = np.zeros((output_size[0], output_size[1]), dtype=np.uint8)
                resized_img = cv2.resize(img, (output_size[1], output_size[0]))

            dst_img_name = img_file.replace('.jpeg', '.png')
            if not dst_img_name.endswith('.png'):
                dst_img_name = img_name + '.png'

            cv2.imwrite(os.path.join(dst_img_dir, dst_img_name), resized_img)
            cv2.imwrite(os.path.join(dst_mask_dir, dst_img_name), mask)

            converted_count += 1

        print(f"  完成: 转换 {converted_count} 张图像")

        if skipped_count > 0:
            print(f"  跳过: {skipped_count} 张图像（无标签或读取失败）")

    print("\n" + "=" * 60)
    print("✅ 转换完成！")
    print(f"输出目录: {seg_data_root}")
    print("\n目录结构:")
    print(f"  {seg_data_root}/")
    print(f"  ├── train/")
    print(f"  │   ├── images/   # 训练图像")
    print(f"  │   └── masks/    # 训练mask")
    print(f"  └── val/")
    print(f"      ├── images/   # 验证图像")
    print(f"      └── masks/    # 验证mask")
    print("=" * 60)


if __name__ == "__main__":
    print("开始转换YOLO数据集为U-Net分割数据集...")
    print(f"源数据: raw_data/")
    print(f"目标数据: seg_data/")
    print(f"输出尺寸: 512x512")
    print()

    convert_yolo_to_seg_dataset(
        yolo_data_root='raw_data',
        seg_data_root='seg_data',
        output_size=(512, 512)
    )