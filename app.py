from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timedelta
from io import StringIO

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

from ai_core.image_pipeline import image_from_data_url, image_to_png_bytes

try:
    from streamlit_image_comparison import image_comparison
except Exception:  # pragma: no cover - keeps the demo usable without the optional widget
    image_comparison = None


PRIMARY_BG = "#0E1117"
TECH_BLUE = "#00CCFF"
LESION_RED = "#FF4B4B"
SUCCESS_GREEN = "#00FF88"
DEFAULT_API_BASE_URL = os.environ.get("MRI_API_BASE_URL", "http://127.0.0.1:8000")


st.set_page_config(
    page_title="智影下沉——基层 MRI 影像焕能平台",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background:
                radial-gradient(circle at 14% 8%, rgba(0, 204, 255, 0.16), transparent 26rem),
                linear-gradient(145deg, {PRIMARY_BG} 0%, #10151f 50%, #071016 100%);
            color: #E6EDF3;
        }}
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #111827 0%, #0B1220 100%);
            border-right: 1px solid rgba(0, 204, 255, 0.18);
        }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] label {{
            color: #DDEBFF;
        }}
        div[data-testid="stFileUploader"] section {{
            background: rgba(22, 27, 34, 0.88);
            border: 1px dashed rgba(0, 204, 255, 0.46);
            border-radius: 12px;
            box-shadow: 0 14px 40px rgba(0, 0, 0, 0.28);
        }}
        .stButton > button,
        .stDownloadButton > button {{
            width: 100%;
            color: #001018;
            background: linear-gradient(135deg, {TECH_BLUE}, #7AE7FF);
            border: 0;
            border-radius: 12px;
            box-shadow: 0 12px 28px rgba(0, 204, 255, 0.24);
            font-weight: 700;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            color: #001018;
            border: 0;
            filter: brightness(1.08);
        }}
        div[data-testid="metric-container"] {{
            background: rgba(22, 27, 34, 0.82);
            border: 1px solid rgba(0, 204, 255, 0.18);
            border-radius: 12px;
            padding: 18px 18px 14px;
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.26);
        }}
        .hero-panel {{
            padding: 26px 28px;
            border: 1px solid rgba(0, 204, 255, 0.20);
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(22, 27, 34, 0.88), rgba(8, 19, 27, 0.78));
            box-shadow: 0 24px 54px rgba(0, 0, 0, 0.34);
            margin-bottom: 22px;
        }}
        .hero-title {{
            margin: 0;
            font-size: clamp(30px, 4vw, 54px);
            line-height: 1.05;
            letter-spacing: 0;
        }}
        .hero-copy {{
            color: #B8C7D9;
            font-size: 17px;
            line-height: 1.75;
            margin: 12px 0 0;
            max-width: 920px;
        }}
        .section-title {{
            color: #F8FBFF;
            font-size: 22px;
            font-weight: 800;
            margin: 24px 0 12px;
        }}
        .status-chip {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            color: {SUCCESS_GREEN};
            background: rgba(0, 255, 136, 0.10);
            border: 1px solid rgba(0, 255, 136, 0.26);
            border-radius: 999px;
            padding: 6px 12px;
            font-size: 14px;
            font-weight: 700;
        }}
        .report-box {{
            background: rgba(22, 27, 34, 0.78);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 12px;
            padding: 16px;
        }}
        .footer {{
            color: #8191A6;
            text-align: center;
            padding: 26px 0 12px;
            border-top: 1px solid rgba(255, 255, 255, 0.08);
            margin-top: 28px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def normalize_api_url(api_base_url: str) -> str:
    return api_base_url.strip().rstrip("/")


def sidebar_controls() -> tuple[object | None, int, int, int, bool, str, str, int, str, str]:
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding:18px;border-radius:16px;background:rgba(0,204,255,.10);border:1px solid rgba(0,204,255,.28);text-align:center;margin-bottom:18px;">
                <div style="font-size:34px;">AI MRI</div>
                <div style="color:{TECH_BLUE};font-weight:800;margin-top:6px;">智影下沉</div>
                <div style="color:#A9B9CC;font-size:13px;margin-top:4px;">FastAPI 推理架构</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        api_base_url = st.text_input("FastAPI 地址", value=DEFAULT_API_BASE_URL)
        uploaded = st.file_uploader(
            "上传低场强影像",
            type=["png", "jpg", "jpeg", "nii", "nii.gz"],
            help="支持演示用 PNG/JPG，也支持 .nii/.nii.gz 文件的模拟切片预览。",
        )
        denoise_strength = st.slider("去噪强度", 0, 100, 58, 1)
        upscale_factor = st.slider("超分倍率", 1, 4, 2, 1)
        confidence = st.slider("分割置信度", 50, 99, 86, 1)
        with st.expander("真实超分模型", expanded=False):
            use_real_model = st.checkbox("启用真实超分推理", value=False)
            model_path = st.text_input(
                "模型 / MONAI Bundle 路径",
                value="weights/generator_epoch_20.pth",
                disabled=not use_real_model,
                help="路径由 FastAPI 后端解析，支持 MRI-Super-Resolution 的 generator_epoch_*.pth、pretrain_epoch_*.pth、fsrcnn_epoch_*.pth，也支持 TorchScript/ONNX 或 MONAI Bundle。",
            )
            device = st.selectbox("推理设备", ["cpu", "cuda"], disabled=not use_real_model)
            input_channels = st.selectbox(
                "模型输入通道",
                [1, 3],
                format_func=lambda value: "灰度 1 通道" if value == 1 else "RGB 3 通道",
                disabled=not use_real_model,
            )
            normalize_mode = st.selectbox(
                "归一化方式",
                ["0_1", "minus_one_one"],
                format_func=lambda value: "0~1" if value == "0_1" else "-1~1",
                disabled=not use_real_model,
            )
        st.markdown(
            f"""
            <div class="status-chip" style="margin-top:18px;">
                <span>●</span><span>前端通过 HTTP API 调用后端</span>
            </div>
            <div style="color:#8EA2B8;font-size:13px;line-height:1.7;margin-top:12px;">
                当前链路：Streamlit → FastAPI → AI 推理模块 → 图像结果。
            </div>
            """,
            unsafe_allow_html=True,
        )
    return (
        uploaded,
        denoise_strength,
        upscale_factor,
        confidence,
        use_real_model,
        model_path,
        device,
        input_channels,
        normalize_mode,
        normalize_api_url(api_base_url),
    )


def call_health(api_base_url: str) -> dict[str, str]:
    response = requests.get(f"{api_base_url}/api/health", timeout=5)
    response.raise_for_status()
    return response.json()


def call_enhance_api(
    api_base_url: str,
    uploaded_file: object | None,
    denoise_strength: int,
    upscale_factor: int,
    confidence: int,
    use_real_model: bool,
    model_path: str,
    device: str,
    input_channels: int,
    normalize_mode: str,
) -> dict[str, object]:
    data = {
        "denoise_strength": str(denoise_strength),
        "upscale_factor": str(upscale_factor),
        "confidence": str(confidence),
        "use_real_model": str(use_real_model).lower(),
        "model_path": model_path,
        "device": device,
        "input_channels": str(input_channels),
        "normalize_mode": normalize_mode,
    }
    files = None
    if uploaded_file is not None:
        mime_type = getattr(uploaded_file, "type", None) or "application/octet-stream"
        files = {
            "file": (
                getattr(uploaded_file, "name", "upload.png"),
                uploaded_file.getvalue(),
                mime_type,
            )
        }

    response = requests.post(
        f"{api_base_url}/api/enhance",
        data=data,
        files=files,
        timeout=180,
    )
    response.raise_for_status()
    return response.json()


def call_report_preview(api_base_url: str, confidence: int, backend_name: str) -> list[list[str]]:
    response = requests.post(
        f"{api_base_url}/api/report-preview",
        json={
            "confidence": confidence,
            "enhancement_backend": backend_name,
        },
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["rows"]


def call_analysis_api(api_base_url: str, result: dict[str, object]) -> dict[str, object]:
    payload = {
        "metrics": result["metrics"],
        "backend_name": result["backend_name"],
        "segmentation_backend": result.get("segmentation_backend", ""),
        "mask_area_percent": result.get("mask_area_percent", 0),
        "used_fallback": result.get("used_fallback", True),
        "warning": result.get("warning", ""),
        "report_rows": result.get("report_rows", []),
    }
    response = requests.post(
        f"{api_base_url}/api/analyze-result",
        json=payload,
        timeout=90,
    )
    response.raise_for_status()
    return response.json()


def call_brats_segmentation_api(
    api_base_url: str,
    t1c_file: object,
    t1_file: object,
    t2_file: object,
    flair_file: object,
    device: str,
) -> dict[str, object]:
    upload_map = {
        "t1c": t1c_file,
        "t1": t1_file,
        "t2": t2_file,
        "flair": flair_file,
    }
    files = {
        field_name: (
            getattr(uploaded_file, "name", f"{field_name}.nii.gz"),
            uploaded_file.getvalue(),
            "application/gzip" if str(getattr(uploaded_file, "name", "")).endswith(".gz") else "application/octet-stream",
        )
        for field_name, uploaded_file in upload_map.items()
    }
    response = requests.post(
        f"{api_base_url}/api/segment-brats",
        data={"device": device},
        files=files,
        timeout=900,
    )
    response.raise_for_status()
    return response.json()


def analysis_json_bytes(result: dict[str, object], analysis_result: dict[str, object]) -> bytes:
    payload = {
        "backend_name": result.get("backend_name"),
        "segmentation_backend": result.get("segmentation_backend"),
        "mask_area_percent": result.get("mask_area_percent"),
        "metrics": result.get("metrics"),
        "report_rows": result.get("report_rows"),
        "analysis": analysis_result.get("analysis"),
        "export_rows": analysis_result.get("export_rows"),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def analysis_csv_bytes(analysis_result: dict[str, object]) -> bytes:
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["项目", "结果"])
    for row in analysis_result.get("export_rows", []):
        writer.writerow(row)
    analysis = analysis_result.get("analysis", {})
    if isinstance(analysis, dict):
        writer.writerow(["总结", analysis.get("summary", "")])
        writer.writerow(["风险等级", analysis.get("risk_level", "")])
        writer.writerow(["建议", analysis.get("recommendation", "")])
        writer.writerow(["免责声明", analysis.get("disclaimer", "")])
    return buffer.getvalue().encode("utf-8-sig")


def render_deepseek_analysis(result: dict[str, object], analysis_result: dict[str, object]) -> None:
    analysis = analysis_result.get("analysis", {})
    if not isinstance(analysis, dict):
        st.warning("AI 分析结果格式异常。")
        return

    source = analysis.get("source", "unknown")
    model = analysis.get("model", "unknown")
    st.markdown("#### DeepSeek 结果分析")
    st.caption(f"分析来源：{source} | 模型：{model}")
    st.write(analysis.get("summary", ""))
    st.metric("风险等级", analysis.get("risk_level", "未知"))
    findings = analysis.get("key_findings", [])
    if findings:
        st.markdown("**关键发现**")
        for item in findings:
            st.write(f"- {item}")
    st.info(analysis.get("recommendation", ""))
    follow_up = analysis.get("follow_up", [])
    if follow_up:
        st.markdown("**后续建议**")
        for item in follow_up:
            st.write(f"- {item}")
    if analysis.get("error"):
        st.caption(f"提示：{analysis['error']}")
    st.caption(analysis.get("disclaimer", ""))

    st.download_button(
        "导出分析 JSON",
        data=analysis_json_bytes(result, analysis_result),
        file_name="mri_ai_analysis.json",
        mime="application/json",
    )
    st.download_button(
        "导出分析 CSV",
        data=analysis_csv_bytes(analysis_result),
        file_name="mri_ai_analysis.csv",
        mime="text/csv",
    )


def render_comparison(raw_image: Image.Image, enhanced_image: Image.Image) -> None:
    raw_preview = raw_image.resize((640, 640))
    enhanced_preview = enhanced_image.resize((640, 640))
    if image_comparison:
        image_comparison(
            img1=raw_preview,
            img2=enhanced_preview,
            label1="原始低场强图像",
            label2="增强高清图像",
            width=720,
            starting_position=50,
        )
        return

    left, right = st.columns(2)
    with left:
        st.image(raw_preview, caption="原始低场强图像", use_container_width=True)
    with right:
        st.image(enhanced_preview, caption="增强高清图像", use_container_width=True)
    st.caption("未检测到 streamlit-image-comparison，已自动切换为双栏对比展示。")


def render_diagnostic_metrics(metrics: dict[str, str]) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("PSNR 提升", metrics["psnr_gain"], metrics["psnr_delta"])
    col2.metric("信噪比 SNR", metrics["snr"], metrics["snr_delta"])
    col3.metric("病灶检出概率", metrics["lesion_probability"], metrics["lesion_delta"])
    col4.metric("Mask 面积占比", metrics.get("mask_area_percent", "0.00%"), "自动分割")


def render_report(
    api_base_url: str,
    enhanced_image: Image.Image,
    confidence: int,
    backend_name: str,
) -> None:
    rows = call_report_preview(api_base_url, confidence, backend_name)
    report = pd.DataFrame(rows, columns=["项目", "结果"])
    patient_id = rows[0][1]
    st.markdown('<div class="report-box">', unsafe_allow_html=True)
    st.dataframe(report, hide_index=True, use_container_width=True)
    st.download_button(
        "下载增强图像 PNG",
        data=image_to_png_bytes(enhanced_image),
        file_name=f"{patient_id}_enhanced.png",
        mime="image/png",
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_network_chart() -> None:
    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    times = [now - timedelta(hours=23 - idx) for idx in range(24)]
    base = np.array([18, 20, 16, 15, 19, 30, 46, 62, 74, 81, 78, 84, 92, 88, 96, 110, 118, 104, 90, 76, 64, 52, 38, 28])
    chart_data = pd.DataFrame(
        {
            "乡镇卫生院上传量": base,
            "云端增强回传量": (base * 0.91).astype(int),
            "AI 分割调用量": (base * 0.64).astype(int),
        },
        index=pd.to_datetime(times),
    )
    st.area_chart(chart_data, use_container_width=True, color=[TECH_BLUE, SUCCESS_GREEN, LESION_RED])


def render_brats_segmentation(api_base_url: str) -> None:
    st.markdown('<div class="section-title">标准 NIfTI 病灶分割</div>', unsafe_allow_html=True)
    with st.expander("MONAI BraTS 四模态自动找病灶", expanded=False):
        st.caption(
            "真实病灶分割需要 3D NIfTI 输入，并且四个序列要完成配准、方向一致、shape 一致。"
            "推荐文件顺序：T1c、T1、T2、FLAIR。"
        )
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            t1c_file = st.file_uploader("T1c / T1CE", type=["nii", "gz"], key="brats_t1c")
        with col2:
            t1_file = st.file_uploader("T1", type=["nii", "gz"], key="brats_t1")
        with col3:
            t2_file = st.file_uploader("T2", type=["nii", "gz"], key="brats_t2")
        with col4:
            flair_file = st.file_uploader("FLAIR", type=["nii", "gz"], key="brats_flair")

        device = st.selectbox("BraTS 分割推理设备", ["cpu", "cuda"], key="brats_device")
        required_files = [t1c_file, t1_file, t2_file, flair_file]
        if st.button("运行标准模型自动勾画病灶"):
            if any(file is None for file in required_files):
                st.warning("请同时上传 T1c、T1、T2、FLAIR 四个 NIfTI 文件。")
            else:
                with st.spinner("正在调用 MONAI BraTS 分割模型，CPU 首次推理可能需要几分钟..."):
                    try:
                        st.session_state.brats_result = call_brats_segmentation_api(
                            api_base_url,
                            t1c_file,
                            t1_file,
                            t2_file,
                            flair_file,
                            device,
                        )
                    except requests.RequestException as exc:
                        st.error(f"调用 /api/segment-brats 失败：{exc}")

        result = st.session_state.get("brats_result")
        if not result:
            st.info("JPG 上传适合课堂演示；真正符合医学影像分割标准的入口是这里的四模态 NIfTI。")
            return

        st.success(str(result.get("summary", "")))
        st.caption(
            f"后端：{result.get('backend_name', '')} | 标准：{result.get('standard', '')} | "
            f"切片：{result.get('slice_index', '')}"
        )
        left, right = st.columns(2)
        with left:
            st.image(
                image_from_data_url(str(result["overlay_png"])),
                caption="FLAIR 切片 + 模型病灶勾画",
                use_container_width=True,
            )
        with right:
            st.image(
                image_from_data_url(str(result["mask_png"])),
                caption="TC / WT / ET 标签 Mask",
                use_container_width=True,
            )

        label_voxels = result.get("label_voxels", {})
        label_percent = result.get("label_percent", {})
        if isinstance(label_voxels, dict) and isinstance(label_percent, dict):
            rows = [
                [label, label_voxels.get(label, 0), f"{label_percent.get(label, 0):.4f}%"]
                for label in label_voxels
            ]
            st.dataframe(
                pd.DataFrame(rows, columns=["分割区域", "体素数", "全体积占比"]),
                hide_index=True,
                use_container_width=True,
            )
        st.code(str(result.get("output_nifti_path", "")), language="text")


def main() -> None:
    inject_css()
    (
        uploaded,
        denoise_strength,
        upscale_factor,
        confidence,
        use_real_model,
        model_path,
        device,
        input_channels,
        normalize_mode,
        api_base_url,
    ) = sidebar_controls()

    st.markdown(
        """
        <div class="hero-panel">
            <div class="status-chip">● FastAPI 推理后端已接入</div>
            <h1 class="hero-title">智影下沉——基层 MRI 影像焕能平台</h1>
            <p class="hero-copy">
                页面负责交互与展示，FastAPI 后端负责上传接收、图像增强、真实模型推理、
                Mask 生成和报告数据输出，形成更接近项目化部署的架构。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        health = call_health(api_base_url)
        st.caption(f"后端状态：{health['status']} | {api_base_url}")
    except requests.RequestException as exc:
        st.error(f"FastAPI 后端不可用：{exc}")
        st.stop()

    with st.spinner("正在调用 FastAPI 影像增强接口..."):
        try:
            result = call_enhance_api(
                api_base_url,
                uploaded,
                denoise_strength,
                upscale_factor,
                confidence,
                use_real_model,
                model_path,
                device,
                input_channels,
                normalize_mode,
            )
        except requests.RequestException as exc:
            st.error(f"调用 /api/enhance 失败：{exc}")
            st.stop()

    raw_image = image_from_data_url(str(result["raw_image_png"]))
    enhanced_image = image_from_data_url(str(result["enhanced_image_png"]))
    mask_overlay = image_from_data_url(str(result["mask_overlay_png"]))
    metrics = result["metrics"]
    backend_name = str(result["backend_name"])
    segmentation_backend = str(result.get("segmentation_backend", "图像分割"))
    mask_area_percent = result.get("mask_area_percent", 0)

    st.markdown('<div class="section-title">影像增强对比</div>', unsafe_allow_html=True)
    if result.get("warning"):
        st.warning(str(result["warning"]))
    elif result.get("used_fallback"):
        st.caption(f"当前增强后端：{backend_name}")
    else:
        st.success(f"当前增强后端：{backend_name}")
    render_comparison(raw_image, enhanced_image)

    st.markdown('<div class="section-title">AI 诊断面板</div>', unsafe_allow_html=True)
    render_diagnostic_metrics(metrics)

    left, right = st.columns([1.2, 0.8])
    with left:
        if "show_mask" not in st.session_state:
            st.session_state.show_mask = False
        if st.button("开启 AI 自动勾画"):
            st.session_state.show_mask = True
        if st.session_state.show_mask:
            st.image(
                mask_overlay,
                caption=f"增强影像 + 病灶分割 Mask | {segmentation_backend} | 面积占比 {mask_area_percent}%",
                use_container_width=True,
            )
        else:
            st.image(enhanced_image, caption="增强高清图像", use_container_width=True)
    with right:
        st.info("AI 发现左侧颞叶存在疑似异常信号，建议结合 T2 序列进一步观察。")
        if st.button("导出电子诊断报告"):
            st.session_state.show_report = True
        if st.session_state.get("show_report", False):
            render_report(api_base_url, enhanced_image, confidence, backend_name)
        if st.button("DeepSeek 分析结果"):
            try:
                st.session_state.deepseek_analysis = call_analysis_api(api_base_url, result)
            except requests.RequestException as exc:
                st.error(f"DeepSeek 分析接口调用失败：{exc}")
        if st.session_state.get("deepseek_analysis"):
            render_deepseek_analysis(result, st.session_state.deepseek_analysis)

    render_brats_segmentation(api_base_url)

    st.markdown('<div class="section-title">基层医疗网络状态</div>', unsafe_allow_html=True)
    render_network_chart()

    st.markdown(
        '<div class="footer">国家分级诊疗制度支撑项目 | 2026 互联网+ 参赛作品</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
