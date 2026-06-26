from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


CONSENT_NOTICE = (
    "仅限在被比对人明确授权、符合法律法规和单位制度的场景中使用；"
    "输出结果只作为人工复核参考，不能作为唯一身份认定依据。"
)


@dataclass
class FaceQuality:
    bbox: list[float]
    det_score: float
    width: float
    height: float
    area: float


@dataclass
class CompareResult:
    engine: str
    model: str
    cosine_similarity: float
    display_similarity_percent: float
    euclidean_distance: float
    image_a_face: FaceQuality | dict[str, Any]
    image_b_face: FaceQuality | dict[str, Any]
    threshold: float | None
    threshold_decision: bool | None
    notice: str


def read_image_bgr(image_path: Path) -> np.ndarray:
    import cv2

    if not image_path.exists():
        raise FileNotFoundError(f"图片不存在：{image_path}")
    data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{image_path}")
    return image


def write_image_unicode(image_path: Path, image: np.ndarray) -> None:
    import cv2

    image_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = image_path.suffix or ".jpg"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"无法编码图片：{image_path}")
    encoded.tofile(str(image_path))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 1e-8:
        raise ValueError("人脸特征向量为空，无法计算相似度。")
    return float(np.dot(a, b) / denominator)


def display_percent_from_cosine(score: float) -> float:
    """把 cosine 映射为便于展示的 0-100 分，不等同于生产阈值。"""
    return round(max(0.0, min(100.0, (score + 1.0) * 50.0)), 2)


def face_quality_from_insightface(face: Any) -> FaceQuality:
    bbox = [float(x) for x in face.bbox.tolist()]
    width = max(0.0, bbox[2] - bbox[0])
    height = max(0.0, bbox[3] - bbox[1])
    return FaceQuality(
        bbox=[round(x, 2) for x in bbox],
        det_score=round(float(face.det_score), 6),
        width=round(width, 2),
        height=round(height, 2),
        area=round(width * height, 2),
    )


def choose_face(faces: list[Any], image_label: str) -> Any:
    if not faces:
        raise RuntimeError(f"{image_label} 未检测到人脸。")
    return max(
        faces,
        key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])),
    )


def compare_with_insightface(
    image_a: Path,
    image_b: Path,
    model_name: str,
    provider: str,
    threshold: float | None,
    save_debug_dir: Path | None,
) -> CompareResult:
    try:
        import cv2
        from insightface.app import FaceAnalysis
    except ImportError as exc:
        raise RuntimeError(
            "缺少 InsightFace 依赖。建议新建 Python 3.10/3.11 环境后安装："
            "pip install -r requirements-face-insightface.txt"
        ) from exc

    providers = ["CPUExecutionProvider"]
    ctx_id = -1
    if provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ctx_id = 0

    app = FaceAnalysis(name=model_name, providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=(640, 640))

    img_a = read_image_bgr(image_a)
    img_b = read_image_bgr(image_b)
    faces_a = app.get(img_a)
    faces_b = app.get(img_b)
    face_a = choose_face(faces_a, "image_a")
    face_b = choose_face(faces_b, "image_b")

    score = cosine_similarity(face_a.normed_embedding, face_b.normed_embedding)
    distance = float(np.linalg.norm(face_a.normed_embedding - face_b.normed_embedding))
    decision = None if threshold is None else bool(score >= threshold)

    if save_debug_dir:
        save_debug_dir.mkdir(parents=True, exist_ok=True)
        for source, faces, name in [(img_a, faces_a, "image_a_detected.jpg"), (img_b, faces_b, "image_b_detected.jpg")]:
            debug = source.copy()
            for face in faces:
                x1, y1, x2, y2 = [int(x) for x in face.bbox]
                cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 204, 255), 2)
                cv2.putText(
                    debug,
                    f"{face.det_score:.3f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 204, 255),
                    2,
                )
            write_image_unicode(save_debug_dir / name, debug)

    return CompareResult(
        engine="insightface",
        model=model_name,
        cosine_similarity=round(score, 6),
        display_similarity_percent=display_percent_from_cosine(score),
        euclidean_distance=round(distance, 6),
        image_a_face=face_quality_from_insightface(face_a),
        image_b_face=face_quality_from_insightface(face_b),
        threshold=threshold,
        threshold_decision=decision,
        notice=CONSENT_NOTICE,
    )


def compare_with_deepface_retinaface(
    image_a: Path,
    image_b: Path,
    threshold: float | None,
) -> CompareResult:
    try:
        from deepface import DeepFace
    except ImportError as exc:
        raise RuntimeError(
            "缺少 DeepFace/RetinaFace 依赖。建议新建 Python 3.10/3.11 环境后安装："
            "pip install -r requirements-face-retinaface.txt"
        ) from exc

    raw = DeepFace.verify(
        img1_path=str(image_a),
        img2_path=str(image_b),
        model_name="ArcFace",
        detector_backend="retinaface",
        distance_metric="cosine",
        enforce_detection=True,
        align=True,
    )
    distance = float(raw["distance"])
    score = 1.0 - distance
    decision = None if threshold is None else bool(score >= threshold)
    return CompareResult(
        engine="deepface-retinaface",
        model="RetinaFace + ArcFace",
        cosine_similarity=round(score, 6),
        display_similarity_percent=display_percent_from_cosine(score),
        euclidean_distance=round(distance, 6),
        image_a_face={"facial_area": raw.get("facial_areas", {}).get("img1")},
        image_b_face={"facial_area": raw.get("facial_areas", {}).get("img2")},
        threshold=threshold,
        threshold_decision=decision,
        notice=CONSENT_NOTICE,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="本地授权人脸相似度比对脚本。仅输出模型相似度，结果需人工复核。",
    )
    parser.add_argument("--image-a", required=True, type=Path, help="第一张人脸图片路径")
    parser.add_argument("--image-b", required=True, type=Path, help="第二张人脸图片路径")
    parser.add_argument(
        "--engine",
        choices=["insightface", "deepface-retinaface"],
        default="insightface",
        help="insightface 更轻量；deepface-retinaface 严格使用 RetinaFace 检测 + ArcFace 比对，但依赖更重。",
    )
    parser.add_argument("--model", default="buffalo_l", help="InsightFace 模型包名，默认 buffalo_l")
    parser.add_argument("--provider", choices=["cpu", "cuda"], default="cpu", help="推理设备")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="可选阈值。不同模型/数据集阈值不同，生产环境必须用本地验证集校准。",
    )
    parser.add_argument(
        "--save-debug-dir",
        type=Path,
        default=None,
        help="可选：保存检测框图片，便于检查是否检测到了正确的人脸。",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.engine == "deepface-retinaface":
            result = compare_with_deepface_retinaface(args.image_a, args.image_b, args.threshold)
        else:
            result = compare_with_insightface(
                args.image_a,
                args.image_b,
                args.model,
                args.provider,
                args.threshold,
                args.save_debug_dir,
            )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "notice": CONSENT_NOTICE}, ensure_ascii=False, indent=2))
        return 2

    print(json.dumps({"ok": True, **asdict(result)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
