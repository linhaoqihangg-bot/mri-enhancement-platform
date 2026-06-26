from __future__ import annotations

from functools import lru_cache
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing_extensions import Annotated

from backend.deepseek_client import analyze_with_deepseek, local_rule_analysis
from ai_core.brats_segmentation import BratsSegmentationEngine
from ai_core.image_pipeline import (
    create_mask_overlay,
    diagnostic_metrics_with_mask,
    image_to_data_url,
    load_uploaded_image_bytes,
    report_rows,
)
from ai_core.super_resolution import (
    SuperResolutionConfig,
    build_super_resolution_engine,
    enhance_with_opencv,
)


app = FastAPI(
    title="智影下沉 MRI Enhancement API",
    version="0.1.0",
    description="FastAPI backend for MRI super-resolution enhancement and report preview.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ReportPreviewRequest(BaseModel):
    confidence: int = 86
    enhancement_backend: str = "OpenCV 演示增强"


class AnalysisRequest(BaseModel):
    metrics: Dict[str, Any]
    backend_name: str
    segmentation_backend: str
    mask_area_percent: float
    used_fallback: bool
    warning: str = ""
    report_rows: List[List[str]] = []


@lru_cache(maxsize=4)
def get_super_resolution_engine(
    model_path: str,
    device: str,
    input_channels: int,
    normalize_mode: str,
):
    return build_super_resolution_engine(
        SuperResolutionConfig(
            model_path=model_path,
            device=device,
            input_channels=input_channels,
            normalize_mode=normalize_mode,
        )
    )


@lru_cache(maxsize=1)
def get_brats_segmentation_engine(device: str = "cpu") -> BratsSegmentationEngine:
    return BratsSegmentationEngine(device=device)


@app.get("/api/health")
def health_check() -> Dict[str, str]:
    return {
        "status": "ok",
        "service": "mri-enhancement-api",
        "architecture": "fastapi-backend",
    }


@app.post("/api/enhance")
async def enhance_image(
    file: Annotated[Optional[UploadFile], File()] = None,
    denoise_strength: Annotated[int, Form()] = 58,
    upscale_factor: Annotated[int, Form()] = 2,
    confidence: Annotated[int, Form()] = 86,
    use_real_model: Annotated[bool, Form()] = False,
    model_path: Annotated[str, Form()] = "weights/generator_epoch_20.pth",
    device: Annotated[str, Form()] = "cpu",
    input_channels: Annotated[int, Form()] = 1,
    normalize_mode: Annotated[str, Form()] = "0_1",
) -> Dict[str, Any]:
    filename = file.filename if file else None
    payload = await file.read() if file else None
    raw_image = load_uploaded_image_bytes(filename, payload)

    used_fallback = True
    warning = ""
    backend_name = "OpenCV 演示增强"

    if use_real_model:
        try:
            engine = get_super_resolution_engine(model_path, device, input_channels, normalize_mode)
            result = engine.predict(raw_image)
            enhanced_image = result.image
            backend_name = result.backend_name
            used_fallback = False
        except Exception as exc:
            warning = f"真实超分模型暂不可用：{exc} 已回退到 OpenCV 演示增强。"
            enhanced_image = enhance_with_opencv(raw_image, denoise_strength, upscale_factor)
    else:
        enhanced_image = enhance_with_opencv(raw_image, denoise_strength, upscale_factor)

    mask_overlay, tumor_mask, mask_area_percent = create_mask_overlay(enhanced_image, confidence)
    metrics = diagnostic_metrics_with_mask(confidence, mask_area_percent)

    return {
        "raw_image_png": image_to_data_url(raw_image),
        "enhanced_image_png": image_to_data_url(enhanced_image),
        "mask_overlay_png": image_to_data_url(mask_overlay),
        "tumor_mask_png": image_to_data_url(tumor_mask),
        "metrics": metrics,
        "report_rows": report_rows(confidence, backend_name),
        "backend_name": backend_name,
        "segmentation_backend": "JPG MRI 高信号阈值 + 形态学分割",
        "mask_area_percent": round(mask_area_percent, 2),
        "used_fallback": used_fallback,
        "warning": warning,
    }


@app.post("/api/report-preview")
def report_preview(request: ReportPreviewRequest) -> Dict[str, Any]:
    return {
        "rows": report_rows(request.confidence, request.enhancement_backend),
    }


@app.post("/api/analyze-result")
def analyze_result(request: AnalysisRequest) -> Dict[str, Any]:
    payload = request.model_dump()
    try:
        analysis = analyze_with_deepseek(payload)
    except Exception as exc:
        analysis = local_rule_analysis(payload, f"DeepSeek 调用失败：{exc}")
    return {
        "analysis": analysis,
        "export_rows": [
            ["增强后端", request.backend_name],
            ["分割后端", request.segmentation_backend],
            ["Mask 面积占比", f"{request.mask_area_percent:.2f}%"],
            ["是否回退", str(request.used_fallback)],
            ["病灶检出概率", str(request.metrics.get("lesion_probability", ""))],
            ["PSNR 提升", str(request.metrics.get("psnr_gain", ""))],
            ["SNR", str(request.metrics.get("snr", ""))],
            ["AI 分析来源", str(analysis.get("source", ""))],
            ["风险等级", str(analysis.get("risk_level", ""))],
            ["建议", str(analysis.get("recommendation", ""))],
        ],
    }


@app.post("/api/segment-brats")
async def segment_brats(
    t1c: Annotated[UploadFile, File()],
    t1: Annotated[UploadFile, File()],
    t2: Annotated[UploadFile, File()],
    flair: Annotated[UploadFile, File()],
    device: Annotated[str, Form()] = "cpu",
) -> Dict[str, Any]:
    uploads = {"t1c": t1c, "t1": t1, "t2": t2, "flair": flair}
    with tempfile.TemporaryDirectory(prefix="brats_upload_") as tmpdir:
        paths: Dict[str, Path] = {}
        for key, upload in uploads.items():
            suffix = ".nii.gz" if upload.filename and upload.filename.endswith(".nii.gz") else ".nii"
            path = Path(tmpdir) / f"{key}{suffix}"
            path.write_bytes(await upload.read())
            paths[key] = path

        engine = get_brats_segmentation_engine(device)
        result = engine.segment(paths)

    return {
        "backend_name": result.backend_name,
        "summary": result.summary,
        "overlay_png": result.overlay_png,
        "mask_png": result.mask_png,
        "slice_index": result.slice_index,
        "label_voxels": result.label_voxels,
        "label_percent": result.label_percent,
        "output_nifti_path": result.output_nifti_path,
        "standard": "BraTS 4-modality NIfTI: T1c, T1, T2, FLAIR",
    }
