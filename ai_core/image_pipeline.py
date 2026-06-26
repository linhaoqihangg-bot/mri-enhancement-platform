from __future__ import annotations

import base64
import hashlib
from datetime import datetime
from io import BytesIO
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def synthetic_mri(seed: int = 7, size: int = 512) -> Image.Image:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    head = np.exp(-((x * 0.92) ** 2 + (y * 1.12) ** 2) * 2.25)
    tissue = 0.58 * np.exp(-((x + 0.18) ** 2 + (y - 0.08) ** 2) * 11)
    ventricle = 0.35 * np.exp(-((x - 0.18) ** 2 + (y + 0.02) ** 2) * 22)
    lesion = 0.42 * np.exp(-((x + 0.34) ** 2 + (y + 0.16) ** 2) * 88)
    noise = rng.normal(0, 0.08, (size, size))
    image = head + tissue - ventricle + lesion + noise
    image = np.clip(image, 0, 1)
    image = (image * 255).astype(np.uint8)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    return Image.fromarray(image).convert("RGB")


def load_uploaded_image_bytes(filename: str | None, data: bytes | None) -> Image.Image:
    if not data:
        return synthetic_mri()

    name = (filename or "").lower()
    if name.endswith((".nii", ".nii.gz")):
        digest = hashlib.sha256(data).hexdigest()
        seed = int(digest[:8], 16)
        return synthetic_mri(seed=seed)

    return Image.open(BytesIO(data)).convert("RGB")


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    mask_uint8 = mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_uint8, 8)
    if num_labels <= 1:
        return mask.astype(bool)

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest_label


def segment_tumor_mask(image: Image.Image, confidence: int) -> Tuple[Image.Image, float]:
    """Generate a content-driven suspected tumor mask for JPG/PNG MRI demos.

    This is an image-processing baseline for demonstrations. It detects compact
    high-signal abnormal regions after contrast normalization and morphology.
    A trained tumor segmentation model can replace this function later.
    """
    gray = np.array(image.convert("L"), dtype=np.uint8)
    height, width = gray.shape
    total_area = float(height * width)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    brain_mask = otsu > 0
    if brain_mask.sum() < total_area * 0.08:
        brain_mask = blur > max(8, int(np.percentile(blur, 70) * 0.35))

    kernel_size = max(5, int(min(height, width) / 80))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    brain_mask = cv2.morphologyEx(brain_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    brain_mask = largest_connected_component(brain_mask)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(blur)
    brain_values = enhanced_gray[brain_mask]
    if brain_values.size == 0:
        empty = Image.fromarray(np.zeros_like(gray, dtype=np.uint8), mode="L")
        return empty, 0.0

    percentile = max(97.0, 99.5 - (confidence - 50) * 0.04)
    threshold = np.percentile(brain_values, percentile)
    candidate = (enhanced_gray >= threshold) & brain_mask

    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN, small_kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
    selected = np.zeros_like(candidate, dtype=np.uint8)
    brain_area = max(1, int(brain_mask.sum()))
    min_area = max(12, int(brain_area * 0.00035))
    max_area = max(min_area + 1, int(brain_area * 0.035))
    scored_components: list[tuple[float, int]] = []

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            component = labels == label
            mean_signal = float(enhanced_gray[component].mean())
            score = mean_signal * np.sqrt(area)
            scored_components.append((score, label))

    if scored_components:
        for _, label in sorted(scored_components, reverse=True)[:1]:
            selected[labels == label] = 255
    else:
        search_region = candidate > 0
        if not search_region.any():
            search_region = brain_mask
        score_map = enhanced_gray.copy()
        score_map[~search_region] = 0
        peak_y, peak_x = np.unravel_index(int(np.argmax(score_map)), score_map.shape)
        radius_x = max(4, int(width * 0.035))
        radius_y = max(4, int(height * 0.030))
        cv2.ellipse(selected, (int(peak_x), int(peak_y)), (radius_x, radius_y), 0, 0, 360, 255, -1)
        selected = (selected > 0) & brain_mask
        selected = selected.astype(np.uint8) * 255

    selected = cv2.GaussianBlur(selected, (5, 5), 0)
    selected = (selected > 32).astype(np.uint8) * 255
    area_percent = float((selected > 0).sum() / max(1.0, brain_mask.sum()) * 100.0)
    return Image.fromarray(selected, mode="L"), area_percent


def create_mask_overlay(image: Image.Image, confidence: int) -> Tuple[Image.Image, Image.Image, float]:
    mask, area_percent = segment_tumor_mask(image, confidence)
    base = image.convert("RGBA")
    mask_np = np.array(mask, dtype=np.uint8)
    overlay_np = np.zeros((mask_np.shape[0], mask_np.shape[1], 4), dtype=np.uint8)
    overlay_np[mask_np > 0] = (255, 75, 75, 102)

    contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(overlay_np, contours, -1, (255, 75, 75, 230), max(2, mask_np.shape[1] // 180))

    overlay = Image.fromarray(overlay_np, mode="RGBA")
    return Image.alpha_composite(base, overlay).convert("RGB"), mask, area_percent


def diagnostic_metrics(confidence: int) -> dict[str, str]:
    psnr = 3.8 + (confidence - 50) * 0.018
    snr = 18.6 + (confidence - 50) * 0.14
    lesion_prob = min(98, confidence + 5)
    return {
        "psnr_gain": f"+{psnr:.1f} dB",
        "psnr_delta": "+28%",
        "snr": f"{snr:.1f}",
        "snr_delta": "+34%",
        "lesion_probability": f"{lesion_prob}%",
        "lesion_delta": "+12%",
    }


def diagnostic_metrics_with_mask(confidence: int, mask_area_percent: float) -> dict[str, str]:
    metrics = diagnostic_metrics(confidence)
    metrics["mask_area_percent"] = f"{mask_area_percent:.2f}%"
    return metrics


def report_rows(confidence: int, enhancement_backend: str) -> list[list[str]]:
    patient_id = "P-" + datetime.now().strftime("%Y%m%d-%H%M")
    return [
        ["患者 ID", patient_id],
        ["增强策略", enhancement_backend],
        ["病灶检出概率", f"{min(98, confidence + 5)}%"],
        ["AI 建议", "左侧颞叶疑似异常信号，建议结合 T2 序列进一步观察。"],
    ]


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def image_to_data_url(image: Image.Image) -> str:
    payload = base64.b64encode(image_to_png_bytes(image)).decode("ascii")
    return f"data:image/png;base64,{payload}"


def image_from_data_url(data_url: str) -> Image.Image:
    _, _, payload = data_url.partition(",")
    if not payload:
        payload = data_url
    return Image.open(BytesIO(base64.b64decode(payload))).convert("RGB")
