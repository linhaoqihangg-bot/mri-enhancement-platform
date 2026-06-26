from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ai_core.mri_super_resolution_models import (
    build_mri_super_resolution_model,
    extract_state_dict,
)


MODEL_SUFFIX_PRIORITY = {
    ".ts": 0,
    ".torchscript": 1,
    ".pt": 2,
    ".pth": 3,
    ".onnx": 4,
}

MODEL_NAME_PRIORITY = (
    "generator_epoch",
    "pretrain_epoch",
    "fsrcnn_epoch",
    "model",
    "super_resolution",
    "discriminator",
)


class ModelNotReadyError(RuntimeError):
    """Raised when a real super-resolution model cannot be loaded yet."""


@dataclass(frozen=True)
class SuperResolutionConfig:
    model_path: str
    device: str = "cpu"
    input_channels: int = 1
    normalize_mode: str = "0_1"


@dataclass
class SuperResolutionResult:
    image: Image.Image
    backend_name: str
    detail: str


def enhance_with_opencv(image: Image.Image, denoise_strength: int, upscale_factor: int) -> Image.Image:
    rgb = np.array(image.convert("RGB"))
    sigma = max(8, int(denoise_strength / 3))
    denoised = cv2.fastNlMeansDenoisingColored(rgb, None, sigma, sigma, 7, 21)
    enhanced = cv2.detailEnhance(denoised, sigma_s=12, sigma_r=0.15)

    if upscale_factor > 1:
        height, width = enhanced.shape[:2]
        enlarged = cv2.resize(
            enhanced,
            (width * upscale_factor, height * upscale_factor),
            interpolation=cv2.INTER_CUBIC,
        )
        enhanced = cv2.resize(enlarged, (width, height), interpolation=cv2.INTER_AREA)

    sharp_kernel = np.array([[0, -1, 0], [-1, 5.35, -1], [0, -1, 0]])
    enhanced = cv2.filter2D(enhanced, -1, sharp_kernel)
    enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
    return Image.fromarray(enhanced)


def resolve_model_file(model_path: str) -> Path:
    if not model_path.strip():
        raise ModelNotReadyError("没有填写模型路径。")

    path = Path(model_path).expanduser()
    if not path.exists():
        raise ModelNotReadyError(f"模型路径不存在：{path}")

    if path.is_file():
        if path.suffix.lower() not in MODEL_SUFFIX_PRIORITY:
            raise ModelNotReadyError(f"暂不支持的模型格式：{path.suffix}")
        return path

    common_candidates = [
        path / "models" / "model.ts",
        path / "models" / "model.pt",
        path / "models" / "model.pth",
        path / "models" / "model.onnx",
        path / "model.ts",
        path / "model.pt",
        path / "model.pth",
        path / "model.onnx",
    ]
    for candidate in common_candidates:
        if candidate.exists():
            return candidate

    candidates = [
        item
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in MODEL_SUFFIX_PRIORITY
    ]
    if not candidates:
        raise ModelNotReadyError(
            "目录里没有找到 .ts、.pt、.pth 或 .onnx 模型文件。"
        )

    return sorted(candidates, key=model_candidate_score)[0]


def model_candidate_score(item: Path) -> tuple[int, int, str]:
    name = item.name.lower()
    name_rank = len(MODEL_NAME_PRIORITY)
    for index, marker in enumerate(MODEL_NAME_PRIORITY):
        if marker in name:
            name_rank = index
            break
    return (MODEL_SUFFIX_PRIORITY[item.suffix.lower()], name_rank, str(item))


def preprocess_image(
    image: Image.Image,
    input_channels: int,
    normalize_mode: str,
) -> np.ndarray:
    if input_channels == 1:
        arr = np.array(image.convert("L"), dtype=np.float32)
        arr = arr[None, None, :, :]
    elif input_channels == 3:
        arr = np.array(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1)
        arr = arr[None, :, :, :]
    else:
        raise ValueError("input_channels 只支持 1 或 3。")

    arr = arr / 255.0
    if normalize_mode == "minus_one_one":
        arr = arr * 2.0 - 1.0
    return arr.astype(np.float32)


def postprocess_array(output: Any, normalize_mode: str) -> Image.Image:
    if isinstance(output, (list, tuple)):
        output = output[0]

    if hasattr(output, "detach"):
        output = output.detach().cpu().numpy()

    arr = np.asarray(output)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = arr.transpose(1, 2, 0)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]

    if np.issubdtype(arr.dtype, np.floating):
        if normalize_mode == "minus_one_one" and arr.min() < 0:
            arr = (arr + 1.0) / 2.0
        if arr.max() > 2.0:
            arr = arr / 255.0
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).round().astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L").convert("RGB")
    return Image.fromarray(arr).convert("RGB")


class TorchSuperResolutionEngine:
    def __init__(self, model_file: Path, config: SuperResolutionConfig):
        try:
            import torch
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ModelNotReadyError("需要先安装 torch 才能加载 PyTorch/TorchScript 模型。") from exc

        self.torch = torch
        self.model_file = model_file
        self.config = config
        self.device = torch.device(config.device if config.device == "cuda" and torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_file)
        self.model.eval()
        self.model.to(self.device)

    def _load_model(self, model_file: Path) -> Any:
        try:
            return self.torch.jit.load(str(model_file), map_location=self.device)
        except Exception:
            loaded = self.torch.load(str(model_file), map_location=self.device)
            state_dict = extract_state_dict(loaded)
            if state_dict is not None:
                try:
                    model, backend_name = build_mri_super_resolution_model(model_file, state_dict)
                except ValueError as exc:
                    raise ModelNotReadyError(
                        ".pth/.pt 是 state_dict，但无法判断模型架构。"
                        "请把权重文件命名为 generator_epoch_*.pth、pretrain_epoch_*.pth 或 fsrcnn_epoch_*.pth。"
                    ) from exc
                missing, unexpected = model.load_state_dict(state_dict, strict=False)
                required_missing = [key for key in missing if not key.endswith("num_batches_tracked")]
                if required_missing or unexpected:
                    raise ModelNotReadyError(
                        f"{backend_name} 权重结构不匹配，missing={required_missing[:5]} unexpected={unexpected[:5]}"
                    )
                self.backend_name = backend_name
                return model

            if isinstance(loaded, dict):
                raise ModelNotReadyError(
                    ".pth/.pt 看起来是 state_dict，项目还缺少对应模型结构代码。"
                    "建议先导出 TorchScript 或 ONNX，或把网络结构类加入 ai_core。"
                )
            if not hasattr(loaded, "eval"):
                raise ModelNotReadyError("加载到的 PyTorch 对象不是可推理模型。")
            self.backend_name = "PyTorch 模型对象"
            return loaded

    def predict(self, image: Image.Image) -> SuperResolutionResult:
        tensor_np = preprocess_image(image, self.config.input_channels, self.config.normalize_mode)
        tensor = self.torch.from_numpy(tensor_np).to(self.device)
        with self.torch.no_grad():
            output = self.model(tensor)
        return SuperResolutionResult(
            image=postprocess_array(output, self.config.normalize_mode),
            backend_name=getattr(self, "backend_name", "PyTorch/TorchScript"),
            detail=f"已使用真实超分模型：{self.model_file}",
        )


class OnnxSuperResolutionEngine:
    def __init__(self, model_file: Path, config: SuperResolutionConfig):
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ModelNotReadyError("需要先安装 onnxruntime 才能加载 ONNX 模型。") from exc

        providers = ["CPUExecutionProvider"]
        if config.device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_file), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.model_file = model_file
        self.config = config

    def predict(self, image: Image.Image) -> SuperResolutionResult:
        tensor_np = preprocess_image(image, self.config.input_channels, self.config.normalize_mode)
        output = self.session.run(None, {self.input_name: tensor_np})[0]
        return SuperResolutionResult(
            image=postprocess_array(output, self.config.normalize_mode),
            backend_name="ONNX Runtime",
            detail=f"已使用真实超分模型：{self.model_file}",
        )


def build_super_resolution_engine(config: SuperResolutionConfig) -> TorchSuperResolutionEngine | OnnxSuperResolutionEngine:
    model_file = resolve_model_file(config.model_path)
    if model_file.suffix.lower() == ".onnx":
        return OnnxSuperResolutionEngine(model_file, config)
    return TorchSuperResolutionEngine(model_file, config)
