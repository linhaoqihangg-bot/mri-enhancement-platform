from __future__ import annotations

import json
import os
from typing import Any, Dict

import requests


def local_rule_analysis(payload: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
    metrics = payload.get("metrics") or {}
    mask_area = float(payload.get("mask_area_percent") or 0)
    used_fallback = bool(payload.get("used_fallback"))
    backend_name = str(payload.get("backend_name") or "unknown")

    if mask_area <= 0.1:
        risk_level = "低"
        recommendation = "当前自动分割未发现明显高信号疑似病灶，建议由医生结合原始序列继续阅片。"
    elif mask_area < 2.0:
        risk_level = "中"
        recommendation = "检测到小范围疑似异常高信号区域，建议结合 T2/FLAIR 序列及临床表现复核。"
    else:
        risk_level = "较高"
        recommendation = "检测到较明显疑似异常区域，建议进一步进行多序列 MRI 复查，并由影像科医生确认。"

    quality_note = (
        "当前增强后端为演示/回退增强，结论仅用于流程展示。"
        if used_fallback
        else f"当前增强后端为 {backend_name}，可结合模型验证指标进一步评估。"
    )

    return {
        "source": "local_rule_fallback",
        "model": "local-rules",
        "summary": "系统已完成 MRI 图像增强、疑似病灶分割和指标汇总。",
        "risk_level": risk_level,
        "key_findings": [
            f"Mask 面积占比：{mask_area:.2f}%。",
            f"病灶检出概率：{metrics.get('lesion_probability', '未知')}。",
            quality_note,
        ],
        "recommendation": recommendation,
        "follow_up": [
            "保留原始图、增强图与 Mask 覆盖图，供医生对照阅片。",
            "若用于正式项目，应接入真实超分模型和脑肿瘤分割模型并完成临床验证。",
        ],
        "disclaimer": "该建议由算法生成，仅用于科研、教学和比赛展示，不能替代医生诊断。",
        "error": reason,
    }


def analyze_with_deepseek(payload: Dict[str, Any]) -> Dict[str, Any]:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        return local_rule_analysis(payload, "DEEPSEEK_API_KEY 未配置。")

    base_url = os.environ.get("DEEPSEEK_API_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")

    system_prompt = """
你是一个医学影像 AI 项目答辩助手。请根据 MRI 增强和分割结果生成中文结构化分析。
要求：
1. 必须输出严格 JSON。
2. 不要做最终医学诊断，不要替代医生。
3. 只基于输入指标分析算法结果、质量、风险等级和后续建议。
4. JSON 字段必须包含：summary, risk_level, key_findings, recommendation, follow_up, disclaimer。
示例 JSON：
{
  "summary": "系统已完成图像增强和疑似病灶勾画。",
  "risk_level": "中",
  "key_findings": ["Mask 面积占比为 1.25%。"],
  "recommendation": "建议结合 T2/FLAIR 序列由医生复核。",
  "follow_up": ["导出增强图和分割图。"],
  "disclaimer": "仅用于科研教学，不能替代医生诊断。"
}
"""
    user_prompt = "请用 json 分析以下 MRI AI 输出结果：\n" + json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
    )

    response = requests.post(
        f"{base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "stream": False,
            "max_tokens": 1200,
        },
        timeout=60,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    parsed["source"] = "deepseek"
    parsed["model"] = model
    parsed["error"] = ""
    return parsed
