from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden_channels = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class CoordinateAttention(nn.Module):
    def __init__(self, channels, reduction=32):
        super().__init__()
        hidden_channels = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.act = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, _, h, w = x.size()
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.sigmoid(self.conv_h(x_h))
        a_w = self.sigmoid(self.conv_w(x_w))
        return x * a_h * a_w


def build_attention(channels, attention="ca"):
    if attention == "ca":
        return CoordinateAttention(channels)
    if attention == "se":
        return SEBlock(channels)
    return nn.Identity()


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, attention="ca"):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.attention = build_attention(out_channels, attention)

    def forward(self, x):
        return self.attention(self.double_conv(x))


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, attention="ca"):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, attention=attention),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True, attention="ca"):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels, attention=attention)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = nn.functional.pad(
            x1,
            [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
        )
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class MultiScaleFusion(nn.Module):
    def __init__(self, channels, attention="ca"):
        super().__init__()
        branch_channels = max(channels // 4, 8)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, branch_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(branch_channels),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(channels, branch_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(branch_channels),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(channels, branch_channels, kernel_size=3, padding=2, dilation=2, bias=False),
                    nn.BatchNorm2d(branch_channels),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(channels, branch_channels, kernel_size=3, padding=4, dilation=4, bias=False),
                    nn.BatchNorm2d(branch_channels),
                    nn.ReLU(inplace=True),
                ),
            ]
        )
        self.project = nn.Sequential(
            nn.Conv2d(branch_channels * len(self.branches), channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.attention = build_attention(channels, attention)

    def forward(self, x):
        fused = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.attention(self.project(fused) + x)


class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, bilinear=True, attention="ca"):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.attention = attention

        self.inc = DoubleConv(n_channels, 64, attention=attention)
        self.down1 = Down(64, 128, attention=attention)
        self.down2 = Down(128, 256, attention=attention)
        self.down3 = Down(256, 512, attention=attention)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor, attention=attention)
        self.multi_scale = MultiScaleFusion(1024 // factor, attention=attention)
        self.up1 = Up(1024, 512 // factor, bilinear, attention=attention)
        self.up2 = Up(512, 256 // factor, bilinear, attention=attention)
        self.up3 = Up(256, 128 // factor, bilinear, attention=attention)
        self.up4 = Up(128, 64, bilinear, attention=attention)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.multi_scale(self.down4(x4))
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


class LegacyUNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, bilinear=True):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = LegacyDoubleConv(n_channels, 64)
        self.down1 = LegacyDown(64, 128)
        self.down2 = LegacyDown(128, 256)
        self.down3 = LegacyDown(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = LegacyDown(512, 1024 // factor)
        self.up1 = LegacyUp(1024, 512 // factor, bilinear)
        self.up2 = LegacyUp(512, 256 // factor, bilinear)
        self.up3 = LegacyUp(256, 128 // factor, bilinear)
        self.up4 = LegacyUp(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


class LegacyDoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class LegacyDown(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            LegacyDoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class LegacyUp(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
        self.conv = LegacyDoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = nn.functional.pad(
            x1,
            [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
        )
        return self.conv(torch.cat([x2, x1], dim=1))


class SimpleUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=2):
        super().__init__()
        self.enc1 = LegacyDoubleConv(in_channels, 64)
        self.enc2 = LegacyDoubleConv(64, 128)
        self.enc3 = LegacyDoubleConv(128, 256)
        self.enc4 = LegacyDoubleConv(256, 512)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = LegacyDoubleConv(512, 1024)

        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec1 = LegacyDoubleConv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = LegacyDoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = LegacyDoubleConv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec4 = LegacyDoubleConv(128, 64)
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))

        bottleneck = self.bottleneck(self.pool(enc4))

        up1 = self.up1(bottleneck)
        dec1 = self.dec1(torch.cat([up1, enc4], dim=1))
        up2 = self.up2(dec1)
        dec2 = self.dec2(torch.cat([up2, enc3], dim=1))
        up3 = self.up3(dec2)
        dec3 = self.dec3(torch.cat([up3, enc2], dim=1))
        up4 = self.up4(dec3)
        dec4 = self.dec4(torch.cat([up4, enc1], dim=1))
        return self.final(dec4)


@dataclass(frozen=True)
class AdaptiveROIPlan:
    input_size: int
    padding_ratio: float
    threshold: float
    area_ratio: float
    scale_label: str


def select_adaptive_unet_size(
    xyxy,
    image_shape,
    confidence,
    base_threshold=0.5,
    min_size=384,
    base_size=512,
    max_size=768,
):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    box_w = max(x2 - x1, 1.0)
    box_h = max(y2 - y1, 1.0)
    area_ratio = (box_w * box_h) / max(float(h * w), 1.0)
    short_side = min(box_w, box_h)

    if area_ratio < 0.015 or short_side < 64:
        input_size = max_size
        padding_ratio = 0.45
        threshold = base_threshold - 0.05
        scale_label = "small"
    elif area_ratio > 0.18 or max(box_w / max(w, 1), box_h / max(h, 1)) > 0.65:
        input_size = min_size
        padding_ratio = 0.12
        threshold = base_threshold + 0.03
        scale_label = "large"
    else:
        input_size = base_size
        padding_ratio = 0.25
        threshold = base_threshold
        scale_label = "medium"

    if confidence < 0.45:
        input_size = min(max_size, max(input_size, base_size))
        padding_ratio += 0.08
        threshold -= 0.04

    threshold = float(np.clip(threshold, 0.25, 0.7))
    return AdaptiveROIPlan(input_size, padding_ratio, threshold, area_ratio, scale_label)


def expand_box(xyxy, image_shape, padding_ratio):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    box_w = max(x2 - x1, 1.0)
    box_h = max(y2 - y1, 1.0)
    pad_x = max(int(round(box_w * padding_ratio)), 2)
    pad_y = max(int(round(box_h * padding_ratio)), 2)
    return (
        max(int(round(x1)) - pad_x, 0),
        max(int(round(y1)) - pad_y, 0),
        min(int(round(x2)) + pad_x, w),
        min(int(round(y2)) + pad_y, h),
    )


def prepare_unet_tensor(roi_rgb, input_size, device):
    roi_resized = cv2.resize(roi_rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    roi_resized = np.ascontiguousarray(roi_resized.astype(np.float32) / 255.0)
    tensor = torch.from_numpy(roi_resized).permute(2, 0, 1).unsqueeze(0).to(device)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return (tensor - mean) / std


def logits_to_mask(output, threshold=0.5):
    if output.shape[1] == 1:
        values = output
        if values.min() < 0 or values.max() > 1:
            values = torch.sigmoid(values)
        mask = (values > threshold).float()
        return mask.squeeze().detach().cpu().numpy().astype(np.uint8)

    probabilities = torch.softmax(output, dim=1)
    mask = torch.argmax(probabilities, dim=1)
    return (mask.squeeze().detach().cpu().numpy() > 0).astype(np.uint8)


def _to_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        raise ValueError("Unsupported checkpoint format.")
    return {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def infer_n_classes(state_dict, fallback=1):
    for key in ("outc.conv.weight", "final.weight"):
        if key in state_dict and hasattr(state_dict[key], "shape"):
            return int(state_dict[key].shape[0])
    return fallback


def load_unet_checkpoint(model_path, device=None, n_channels=3, n_classes=1, attention="ca"):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = _to_state_dict(checkpoint)
    n_classes = infer_n_classes(state_dict, fallback=n_classes)

    model = UNet(n_channels=n_channels, n_classes=n_classes, attention=attention).to(device)
    try:
        model.load_state_dict(state_dict)
        architecture = "attention_unet"
    except RuntimeError:
        try:
            model = LegacyUNet(n_channels=n_channels, n_classes=n_classes).to(device)
            model.load_state_dict(state_dict)
            architecture = "legacy_unet"
        except RuntimeError:
            model = SimpleUNet(in_channels=n_channels, out_channels=n_classes).to(device)
            model.load_state_dict(state_dict)
            architecture = "simple_legacy_unet"

    model.eval()
    info = {
        "architecture": architecture,
        "n_classes": n_classes,
        "attention": attention if architecture == "attention_unet" else None,
    }
    return model, device, info


def get_box_values(box):
    xyxy = box.xyxy[0].detach().cpu().tolist()
    confidence = float(box.conf[0].detach().cpu().item()) if hasattr(box, "conf") else 1.0
    class_id = int(box.cls[0].detach().cpu().item()) if hasattr(box, "cls") else 0
    return xyxy, confidence, class_id


def get_class_name(class_names, class_id):
    if isinstance(class_names, dict):
        return class_names.get(class_id, class_names.get(str(class_id), f"class_{class_id}"))
    if isinstance(class_names, (list, tuple)) and class_id < len(class_names):
        return class_names[class_id]
    if class_id == 0:
        return "crack"
    if class_id == 1:
        return "spall"
    return f"class_{class_id}"


def segment_yolo_rois(
    image_bgr,
    boxes,
    unet_model,
    device,
    base_threshold=0.5,
    class_names=None,
    draw_boxes=True,
    alpha=0.35,
    log_fn=None,
):
    if unet_model is None or boxes is None or len(boxes) == 0:
        return image_bgr.copy(), np.zeros(image_bgr.shape[:2], dtype=np.uint8), []

    h, w = image_bgr.shape[:2]
    fused_mask = np.zeros((h, w), dtype=np.uint8)
    class_mask = np.zeros((h, w), dtype=np.uint8)
    roi_infos = []
    colors = [
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
    ]

    for index, box in enumerate(boxes):
        xyxy, confidence, class_id = get_box_values(box)
        plan = select_adaptive_unet_size(xyxy, image_bgr.shape, confidence, base_threshold=base_threshold)
        crop_x1, crop_y1, crop_x2, crop_y2 = expand_box(xyxy, image_bgr.shape, plan.padding_ratio)
        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            continue

        roi_bgr = image_bgr[crop_y1:crop_y2, crop_x1:crop_x2]
        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        roi_tensor = prepare_unet_tensor(roi_rgb, plan.input_size, device)

        with torch.no_grad():
            output = unet_model(roi_tensor)
            roi_mask = logits_to_mask(output, threshold=plan.threshold)

        roi_mask = cv2.resize(
            roi_mask,
            (crop_x2 - crop_x1, crop_y2 - crop_y1),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.uint8)

        target = fused_mask[crop_y1:crop_y2, crop_x1:crop_x2]
        target[:] = np.maximum(target, roi_mask)
        class_region = class_mask[crop_y1:crop_y2, crop_x1:crop_x2]
        class_region[roi_mask > 0] = class_id + 1

        class_name = get_class_name(class_names, class_id)
        roi_info = {
            "index": index + 1,
            "class_id": class_id,
            "class_name": class_name,
            "confidence": confidence,
            "box": tuple(int(round(v)) for v in xyxy),
            "crop_box": (crop_x1, crop_y1, crop_x2, crop_y2),
            "input_size": plan.input_size,
            "threshold": plan.threshold,
            "area_ratio": plan.area_ratio,
            "scale_label": plan.scale_label,
        }
        roi_infos.append(roi_info)
        if log_fn is not None:
            log_fn(
                "  ROI{idx}: {name}, conf={conf:.2f}, box={box}, scale={scale}, "
                "unet={size}, threshold={thr:.2f}".format(
                    idx=roi_info["index"],
                    name=class_name,
                    conf=confidence,
                    box=roi_info["box"],
                    scale=plan.scale_label,
                    size=plan.input_size,
                    thr=plan.threshold,
                )
            )

    result = image_bgr.copy()
    color_layer = np.zeros_like(image_bgr)
    for class_value in np.unique(class_mask):
        if class_value == 0:
            continue
        color_layer[class_mask == class_value] = colors[(class_value - 1) % len(colors)]

    blended = cv2.addWeighted(image_bgr, 1.0 - alpha, color_layer, alpha, 0)
    result[fused_mask > 0] = blended[fused_mask > 0]

    if draw_boxes:
        for info in roi_infos:
            class_id = info["class_id"]
            color = colors[class_id % len(colors)]
            x1, y1, x2, y2 = info["box"]
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, w - 1), min(y2, h - 1)
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            label = f'{info["class_name"]} {info["confidence"]:.2f} {info["input_size"]}'
            cv2.putText(
                result,
                label,
                (x1, max(y1 - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

    return result, fused_mask, roi_infos


def extract_mask_by_classes(mask, roi_infos, target_classes=("crack", "裂缝", 0)):
    if mask is None:
        return None

    target_mask = np.zeros_like(mask, dtype=np.uint8)
    target_names = {str(item).lower() for item in target_classes if not isinstance(item, int)}
    target_ids = {int(item) for item in target_classes if isinstance(item, int)}

    for info in roi_infos:
        class_id = int(info.get("class_id", -1))
        class_name = str(info.get("class_name", "")).lower()
        if class_id not in target_ids and class_name not in target_names:
            continue

        x1, y1, x2, y2 = info["crop_box"]
        target_mask[y1:y2, x1:x2] = np.maximum(
            target_mask[y1:y2, x1:x2],
            mask[y1:y2, x1:x2],
        )

    return target_mask


def analyze_masks_by_class(mask, roi_infos, mm_per_pixel=1.0, min_area=20):
    if mask is None or len(roi_infos) == 0:
        return []

    class_masks = {}
    for info in roi_infos:
        class_id = int(info.get("class_id", -1))
        class_name = str(info.get("class_name", f"class_{class_id}"))
        key = (class_id, class_name)
        if key not in class_masks:
            class_masks[key] = np.zeros_like(mask, dtype=np.uint8)

        x1, y1, x2, y2 = info["crop_box"]
        class_masks[key][y1:y2, x1:x2] = np.maximum(
            class_masks[key][y1:y2, x1:x2],
            mask[y1:y2, x1:x2],
        )

    results = []
    for (class_id, class_name), class_mask in sorted(class_masks.items(), key=lambda item: item[0][0]):
        metrics = analyze_crack_mask(class_mask, mm_per_pixel=mm_per_pixel, min_area=min_area)
        metrics["class_id"] = class_id
        metrics["class_name"] = class_name
        metrics["measurement_source"] = "UNet分割"
        results.append(metrics)

    return results


def analyze_boxes_by_class(boxes, class_names=None, mm_per_pixel=1.0):
    if boxes is None or len(boxes) == 0:
        return []

    grouped = {}
    for box in boxes:
        xyxy, confidence, class_id = get_box_values(box)
        class_name = get_class_name(class_names, class_id)
        key = (class_id, class_name)
        if key not in grouped:
            grouped[key] = []
        grouped[key].append((xyxy, confidence))

    results = []
    mm_per_pixel = float(mm_per_pixel)
    for (class_id, class_name), items in sorted(grouped.items(), key=lambda item: item[0][0]):
        lengths = []
        widths = []
        areas = []
        for xyxy, _ in items:
            x1, y1, x2, y2 = xyxy
            box_w = max(float(x2 - x1), 0.0)
            box_h = max(float(y2 - y1), 0.0)
            lengths.append(max(box_w, box_h))
            widths.append(min(box_w, box_h))
            areas.append(box_w * box_h)

        length_px = float(sum(lengths))
        max_width_px = float(max(widths, default=0.0))
        mean_width_px = float(np.mean(widths)) if widths else 0.0
        max_component_length_px = float(max(lengths, default=0.0))
        area_px = float(sum(areas))
        results.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "component_count": len(items),
                "area_px": area_px,
                "length_px": length_px,
                "max_width_px": max_width_px,
                "mean_width_px": mean_width_px,
                "max_component_length_px": max_component_length_px,
                "length_mm": length_px * mm_per_pixel,
                "max_width_mm": max_width_px * mm_per_pixel,
                "mean_width_mm": mean_width_px * mm_per_pixel,
                "max_component_length_mm": max_component_length_px * mm_per_pixel,
                "area_mm2": area_px * mm_per_pixel * mm_per_pixel,
                "mm_per_pixel": mm_per_pixel,
                "measurement_source": "YOLO检测框估算",
                "components": [],
            }
        )

    return results


def clean_crack_mask(mask, min_area=20):
    if mask is None:
        return None

    binary = (mask > 0).astype(np.uint8)
    if binary.sum() == 0:
        return binary

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    filtered = np.zeros_like(cleaned)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
            filtered[labels == label_id] = 1

    return filtered


def zhang_suen_skeletonize(mask, max_iterations=1000):
    binary = (mask > 0).astype(np.uint8)
    if binary.sum() == 0:
        return binary

    skeleton = binary.copy()
    for _ in range(max_iterations):
        changed = False
        for step in (0, 1):
            padded = np.pad(skeleton, ((1, 1), (1, 1)), mode="constant")
            p1 = padded[1:-1, 1:-1]
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]

            neighbors = [p2, p3, p4, p5, p6, p7, p8, p9]
            transitions = np.zeros_like(p1)
            for current, next_item in zip(neighbors, neighbors[1:] + neighbors[:1]):
                transitions += ((current == 0) & (next_item == 1)).astype(np.uint8)

            neighbor_count = sum(neighbors)
            if step == 0:
                condition_a = (p2 * p4 * p6) == 0
                condition_b = (p4 * p6 * p8) == 0
            else:
                condition_a = (p2 * p4 * p8) == 0
                condition_b = (p2 * p6 * p8) == 0

            removable = (
                (p1 == 1)
                & (neighbor_count >= 2)
                & (neighbor_count <= 6)
                & (transitions == 1)
                & condition_a
                & condition_b
            )

            if np.any(removable):
                skeleton[removable] = 0
                changed = True

        if not changed:
            break

    return skeleton.astype(np.uint8)


def skeletonize_mask(mask):
    binary = (mask > 0).astype(np.uint8)
    if binary.sum() == 0:
        return binary

    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return (cv2.ximgproc.thinning(binary * 255) > 0).astype(np.uint8)

    return zhang_suen_skeletonize(binary)


def calculate_skeleton_length(skeleton):
    skel = (skeleton > 0).astype(np.uint8)
    if skel.sum() == 0:
        return 0.0

    length = 0.0
    h, w = skel.shape
    neighbor_steps = [
        (0, 1, 1.0),
        (1, 0, 1.0),
        (1, 1, float(np.sqrt(2.0))),
        (1, -1, float(np.sqrt(2.0))),
    ]

    for dy, dx, weight in neighbor_steps:
        y1_src = max(0, -dy)
        y1_dst = max(0, dy)
        x1_src = max(0, -dx)
        x1_dst = max(0, dx)
        height = h - abs(dy)
        width = w - abs(dx)
        if height <= 0 or width <= 0:
            continue

        src = skel[y1_src:y1_src + height, x1_src:x1_src + width]
        dst = skel[y1_dst:y1_dst + height, x1_dst:x1_dst + width]
        length += np.logical_and(src > 0, dst > 0).sum() * weight

    return float(length)


def analyze_crack_mask(mask, mm_per_pixel=1.0, min_area=20):
    clean_mask = clean_crack_mask(mask, min_area=min_area)
    if clean_mask is None:
        clean_mask = np.zeros((0, 0), dtype=np.uint8)

    if clean_mask.size == 0 or clean_mask.sum() == 0:
        return {
            "component_count": 0,
            "area_px": 0,
            "length_px": 0.0,
            "max_width_px": 0.0,
            "mean_width_px": 0.0,
            "max_component_length_px": 0.0,
            "length_mm": 0.0,
            "max_width_mm": 0.0,
            "mean_width_mm": 0.0,
            "max_component_length_mm": 0.0,
            "area_mm2": 0.0,
            "mm_per_pixel": float(mm_per_pixel),
            "clean_mask": clean_mask,
            "skeleton_mask": clean_mask,
            "components": [],
        }

    skeleton = skeletonize_mask(clean_mask)
    distance_map = cv2.distanceTransform((clean_mask * 255).astype(np.uint8), cv2.DIST_L2, 5)

    skeleton_points = skeleton > 0
    if skeleton_points.any():
        width_samples = distance_map[skeleton_points] * 2.0
    else:
        width_samples = distance_map[clean_mask > 0] * 2.0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)
    components = []
    for label_id in range(1, num_labels):
        component_mask = (labels == label_id).astype(np.uint8)
        component_skeleton = skeleton * component_mask
        component_length = calculate_skeleton_length(component_skeleton)
        component_points = component_skeleton > 0
        if component_points.any():
            component_widths = distance_map[component_points] * 2.0
        else:
            component_widths = distance_map[component_mask > 0] * 2.0

        components.append(
            {
                "index": len(components) + 1,
                "area_px": int(stats[label_id, cv2.CC_STAT_AREA]),
                "length_px": float(component_length),
                "max_width_px": float(component_widths.max()) if component_widths.size else 0.0,
                "mean_width_px": float(component_widths.mean()) if component_widths.size else 0.0,
            }
        )

    length_px = calculate_skeleton_length(skeleton)
    max_component_length_px = max((item["length_px"] for item in components), default=0.0)
    mm_per_pixel = float(mm_per_pixel)

    return {
        "component_count": len(components),
        "area_px": int(clean_mask.sum()),
        "length_px": float(length_px),
        "max_width_px": float(width_samples.max()) if width_samples.size else 0.0,
        "mean_width_px": float(width_samples.mean()) if width_samples.size else 0.0,
        "max_component_length_px": float(max_component_length_px),
        "length_mm": float(length_px * mm_per_pixel),
        "max_width_mm": float(width_samples.max() * mm_per_pixel) if width_samples.size else 0.0,
        "mean_width_mm": float(width_samples.mean() * mm_per_pixel) if width_samples.size else 0.0,
        "max_component_length_mm": float(max_component_length_px * mm_per_pixel),
        "area_mm2": float(clean_mask.sum() * mm_per_pixel * mm_per_pixel),
        "mm_per_pixel": mm_per_pixel,
        "clean_mask": clean_mask,
        "skeleton_mask": skeleton,
        "components": components,
    }
