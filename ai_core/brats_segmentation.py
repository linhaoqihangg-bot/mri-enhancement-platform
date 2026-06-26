from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import cv2
import nibabel as nib
import numpy as np
from PIL import Image

from ai_core.image_pipeline import image_to_data_url


LABEL_NAMES = {
    1: "TC tumor core",
    2: "WT whole tumor",
    4: "ET enhancing tumor",
}


@dataclass
class BratsSegmentationResult:
    overlay_png: str
    mask_png: str
    slice_index: int
    label_voxels: Dict[str, int]
    label_percent: Dict[str, float]
    backend_name: str
    summary: str
    output_nifti_path: str


def load_nifti_array(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    image = nib.load(str(path))
    data = np.asarray(image.get_fdata(dtype=np.float32))
    return data, image.affine


def normalize_channel(volume: np.ndarray) -> np.ndarray:
    mask = volume != 0
    if not np.any(mask):
        return volume.astype(np.float32)
    values = volume[mask]
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-6:
        std = 1.0
    normalized = (volume - mean) / std
    normalized[~mask] = 0
    return normalized.astype(np.float32)


def load_brats_tensor(paths: Dict[str, str | Path]) -> Tuple[np.ndarray, np.ndarray]:
    volumes = []
    affine = None
    expected_shape = None
    for key in ("t1c", "t1", "t2", "flair"):
        volume, current_affine = load_nifti_array(paths[key])
        if expected_shape is None:
            expected_shape = volume.shape
            affine = current_affine
        elif volume.shape != expected_shape:
            raise ValueError(f"{key} 体数据尺寸 {volume.shape} 与其他序列 {expected_shape} 不一致。")
        volumes.append(normalize_channel(volume))
    stacked = np.stack(volumes, axis=0)[None, ...].astype(np.float32)
    return stacked, affine if affine is not None else np.eye(4)


def logits_to_region_masks(logits: np.ndarray) -> Dict[str, np.ndarray]:
    probs = 1.0 / (1.0 + np.exp(-logits))
    binary = probs > 0.5
    return {
        LABEL_NAMES[1]: binary[0],
        LABEL_NAMES[2]: binary[1],
        LABEL_NAMES[4]: binary[2],
    }


def logits_to_label_map(logits: np.ndarray) -> np.ndarray:
    region_masks = logits_to_region_masks(logits)
    labels = np.zeros(region_masks[LABEL_NAMES[1]].shape, dtype=np.uint8)
    labels[region_masks[LABEL_NAMES[2]]] = 2
    labels[region_masks[LABEL_NAMES[1]]] = 1
    labels[region_masks[LABEL_NAMES[4]]] = 4
    return labels


def volume_to_uint8_slice(volume: np.ndarray, slice_index: int) -> np.ndarray:
    plane = volume[:, :, slice_index].astype(np.float32)
    nonzero = plane[plane != 0]
    if nonzero.size:
        lo, hi = np.percentile(nonzero, [1, 99])
    else:
        lo, hi = float(plane.min()), float(plane.max())
    if hi <= lo:
        hi = lo + 1.0
    plane = np.clip((plane - lo) / (hi - lo), 0, 1)
    return (plane * 255).astype(np.uint8)


def label_slice_to_rgb(label_slice: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*label_slice.shape, 3), dtype=np.uint8)
    rgb[label_slice == 1] = (255, 188, 66)
    rgb[label_slice == 2] = (0, 204, 255)
    rgb[label_slice == 4] = (255, 75, 75)
    return rgb


def create_preview_images(flair: np.ndarray, labels: np.ndarray) -> Tuple[str, str, int]:
    mask_area_by_slice = np.sum(labels > 0, axis=(0, 1))
    slice_index = int(np.argmax(mask_area_by_slice)) if np.any(mask_area_by_slice) else labels.shape[2] // 2
    base = volume_to_uint8_slice(flair, slice_index)
    base_rgb = np.repeat(base[:, :, None], 3, axis=2)
    label_rgb = label_slice_to_rgb(labels[:, :, slice_index])
    mask = labels[:, :, slice_index] > 0
    overlay = base_rgb.copy()
    overlay[mask] = (0.55 * base_rgb[mask] + 0.45 * label_rgb[mask]).astype(np.uint8)

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 75, 75), 2)

    overlay_image = Image.fromarray(np.rot90(overlay), mode="RGB")
    mask_image = Image.fromarray(np.rot90(label_rgb), mode="RGB")
    return image_to_data_url(overlay_image), image_to_data_url(mask_image), slice_index


def label_statistics(region_masks: Dict[str, np.ndarray], volume_shape: Tuple[int, ...]) -> Tuple[Dict[str, int], Dict[str, float]]:
    total = max(1, int(np.prod(volume_shape)))
    counts: Dict[str, int] = {}
    percents: Dict[str, float] = {}
    for name, mask in region_masks.items():
        count = int(np.sum(mask))
        counts[name] = count
        percents[name] = round(count / total * 100.0, 4)
    return counts, percents


class BratsSegmentationEngine:
    def __init__(
        self,
        bundle_dir: str | Path = "bundles/brats_mri_segmentation",
        device: str = "cpu",
    ):
        import torch
        from monai.inferers import SlidingWindowInferer

        self.torch = torch
        self.bundle_dir = Path(bundle_dir)
        self.device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        model_path = self.bundle_dir / "models" / "model.ts"
        if not model_path.exists():
            raise FileNotFoundError(f"未找到 MONAI BraTS 模型：{model_path}")
        self.model = torch.jit.load(str(model_path), map_location=self.device)
        self.model.eval()
        self.inferer = SlidingWindowInferer(roi_size=(240, 240, 160), sw_batch_size=1, overlap=0.5)

    def segment(self, paths: Dict[str, str | Path], output_dir: str | Path = "temp/brats_outputs") -> BratsSegmentationResult:
        tensor_np, affine = load_brats_tensor(paths)
        flair_raw, _ = load_nifti_array(paths["flair"])
        tensor = self.torch.from_numpy(tensor_np).to(self.device)
        with self.torch.no_grad():
            logits = self.inferer(tensor, self.model)
            logits_np = logits.squeeze(0).cpu().numpy()
        region_masks = logits_to_region_masks(logits_np)
        labels = logits_to_label_map(logits_np)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"brats_seg_{uuid.uuid4().hex}.nii.gz"
        nib.save(nib.Nifti1Image(labels.astype(np.uint8), affine), str(output_path))

        overlay_png, mask_png, slice_index = create_preview_images(flair_raw, labels)
        counts, percents = label_statistics(region_masks, labels.shape)
        whole_tumor_voxels = int(np.sum(labels > 0))
        summary = (
            "MONAI BraTS 标准模型未检测到明显肿瘤体素。"
            if whole_tumor_voxels == 0
            else f"MONAI BraTS 标准模型检测到疑似肿瘤区域，非零肿瘤体素约 {whole_tumor_voxels} 个。"
        )
        return BratsSegmentationResult(
            overlay_png=overlay_png,
            mask_png=mask_png,
            slice_index=slice_index,
            label_voxels=counts,
            label_percent=percents,
            backend_name="MONAI brats_mri_segmentation SegResNet",
            summary=summary,
            output_nifti_path=str(output_path),
        )
