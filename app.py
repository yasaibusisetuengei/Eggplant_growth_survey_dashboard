import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO

try:
    import matplotlib_fontja  # noqa: F401
except ImportError:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "sans-serif"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eggplant_survey_app")


@dataclass(frozen=True)
class ThemeColors:
    BG_LIGHT: str = "#FAF5FF"
    FILL_OPTIMAL: str = "#E9D5FF"
    LINE_OPTIMAL_MIN: str = "#A855F7"
    LINE_OPTIMAL_MAX: str = "#C084FC"
    LINE_CURRENT: str = "#6B21A8"
    FILL_CURRENT: str = "#D8B4FE"
    TEXT_DARK: str = "#3B0764"
    TITLE: str = "#4C1D95"
    TREND_LEAF: str = "#7E22CE"
    TREND_FRUIT: str = "#EC4899"
    TREND_FLOWER: str = "#A855F7"


@dataclass(frozen=True)
class AppConfig:
    APP_TITLE: str = "ナス栽培状況解析アプリデモ"
    APP_ICON: str = "🍆"
    BASE_DIR: Path = Path(__file__).resolve().parent

    YOLO_MODEL_REL_PATH: str = "model/eggplant_model_20261209.onnx"
    DEPTH_MODEL_ID: str = "depth-anything/Depth-Anything-V2-Small-hf"
    SAMPLE_IMAGE_KEYS: Dict[str, str] = field(
        default_factory=lambda: {
            "サンプル1 (eggplant_1)": "eggplant_1",
            "サンプル2 (eggplant_2)": "eggplant_2",
        }
    )

    CANVAS_WIDTH: int = 1280
    CANVAS_HEIGHT: int = 960

    # 適正範囲（筑陽・ハウス栽培ベース: 葉面積率%, 花数*10, 果実数*10）
    OPTIMAL_MIN: Tuple[float, float, float] = (20.0, 10.0, 20.0)
    OPTIMAL_MAX: Tuple[float, float, float] = (95.0, 90.0, 60.0)

    SMALL_MAX_CM: float = 10.0
    MEDIUM_MAX_CM: float = 15.0

    MAX_IMAGE_BYTES: int = 15 * 1024 * 1024
    MAX_IMAGE_PIXELS: int = 25_000_000
    MAX_CSV_BYTES: int = 5 * 1024 * 1024
    MAX_CSV_ROWS: int = 10_000
    ALLOWED_IMAGE_EXTS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
    REQUIRED_CSV_COLUMNS: Tuple[str, ...] = ("日時", "葉面積率(%)", "花数", "果実数")


@dataclass(frozen=True)
class AnalysisParams:
    field_name: str
    image: Optional[Image.Image]
    image_name: str
    y_range: Tuple[int, int]
    x_range: Tuple[int, int]
    depth_thresh: float
    hsv_min: Tuple[int, int, int]
    hsv_max: Tuple[int, int, int]
    px_per_cm: float
    past_csv_file: Any
    run_clicked: bool


@dataclass(frozen=True)
class DetectionItem:
    label: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    length_cm: float = 0.0


@dataclass(frozen=True)
class AnalysisResult:
    canvas: np.ndarray
    leaf_pct: float
    flower_count: int
    fruit_count: int
    avg_length_cm: float
    small_cnt: int
    medium_cnt: int
    large_cnt: int
    record: Dict[str, Any]


CONFIG = AppConfig()
COLORS = ThemeColors()


class SecurityUtils:
    """入力検証・パス検証・CSVインジェクション対策を担うユーティリティ"""

    _CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
    _CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

    @classmethod
    def sanitize_text(cls, value: str, max_len: int = 100) -> str:
        cleaned = cls._CONTROL_CHARS_RE.sub("", str(value)).strip()
        return cleaned[:max_len]

    @classmethod
    def sanitize_filename(cls, filename: str, max_len: int = 120) -> str:
        base = Path(str(filename)).name
        cleaned = cls._CONTROL_CHARS_RE.sub("", base).strip()
        return cleaned[:max_len] if cleaned else "unknown_image"

    @classmethod
    def sanitize_csv_cell(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = cls._CONTROL_CHARS_RE.sub(" ", value)
            if cleaned.startswith(cls._CSV_FORMULA_PREFIXES):
                return "'" + cleaned
            return cleaned
        return value

    @classmethod
    def sanitize_dataframe_for_csv(cls, df: pd.DataFrame) -> pd.DataFrame:
        safe_df = df.copy()
        for col in safe_df.select_dtypes(include=["object", "string"]).columns:
            safe_df[col] = safe_df[col].apply(cls.sanitize_csv_cell)
        return safe_df

    @staticmethod
    def safe_resolve_path(base_dir: Path, rel_path: str) -> Path:
        base_resolved = base_dir.resolve()
        candidate = base_resolved / rel_path
        if candidate.is_symlink():
            raise PermissionError("シンボリックリンクの読み込みは許可されていません。")
        resolved = candidate.resolve()
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise PermissionError("基準ディレクトリ外のパスへのアクセスは禁止されています。") from exc
        return resolved

    @classmethod
    def resolve_existing_sample_path(cls, sample_stem: str) -> Optional[Path]:
        """BASE_DIR配下から大文字小文字や配置差を吸収してサンプル画像を安全に検索する"""
        direct_candidates = [
            f"sample/{sample_stem}{ext}" for ext in CONFIG.ALLOWED_IMAGE_EXTS
        ] + [
            f"Eggplant_growth_survey_dashboard/sample/{sample_stem}{ext}" for ext in CONFIG.ALLOWED_IMAGE_EXTS
        ]
        for rel_path in direct_candidates:
            resolved = cls.safe_resolve_path(CONFIG.BASE_DIR, rel_path)
            if resolved.exists() and resolved.is_file():
                return resolved

        base_resolved = CONFIG.BASE_DIR.resolve()
        target_lower = sample_stem.lower()
        for path in base_resolved.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() not in CONFIG.ALLOWED_IMAGE_EXTS:
                continue
            if target_lower in path.stem.lower():
                try:
                    path.resolve().relative_to(base_resolved)
                    return path.resolve()
                except ValueError:
                    continue
        return None

    @classmethod
    def validate_and_load_image(cls, uploaded_file: Any) -> Tuple[Image.Image, str]:
        filename = cls.sanitize_filename(getattr(uploaded_file, "name", "uploaded_image.jpg"))
        ext = Path(filename).suffix.lower()
        if ext not in CONFIG.ALLOWED_IMAGE_EXTS:
            raise ValueError(f"対応していない画像形式です（対応形式: {', '.join(CONFIG.ALLOWED_IMAGE_EXTS)}）。")

        if len(uploaded_file.getvalue()) > CONFIG.MAX_IMAGE_BYTES:
            raise ValueError("画像ファイルサイズが上限（15MB）を超えています。")

        Image.MAX_IMAGE_PIXELS = CONFIG.MAX_IMAGE_PIXELS
        img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        if img.width * img.height > CONFIG.MAX_IMAGE_PIXELS:
            raise ValueError("画像の解像度が上限を超えています。")
        return img, filename

    @classmethod
    def validate_and_load_csv(cls, uploaded_csv: Any) -> pd.DataFrame:
        if len(uploaded_csv.getvalue()) > CONFIG.MAX_CSV_BYTES:
            raise ValueError("CSVファイルサイズが上限（5MB）を超えています。")

        df = pd.read_csv(uploaded_csv, nrows=CONFIG.MAX_CSV_ROWS + 1)
        if len(df) > CONFIG.MAX_CSV_ROWS:
            raise ValueError(f"CSVの行数が上限（{CONFIG.MAX_CSV_ROWS}行）を超えています。")

        missing_cols = [c for c in CONFIG.REQUIRED_CSV_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"CSVに必要な列が不足しています: {', '.join(missing_cols)}")
        return df


class InferenceEngine:
    """YOLOおよびDepth Anything V2モデルの検証・ロード・推論を担当"""

    @staticmethod
    def _validate_onnx_file(model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"モデルファイルが見つかりません: {model_path.name}")
        if model_path.stat().st_size == 0:
            raise ValueError(f"モデルファイルが空です: {model_path.name}")
        with open(model_path, "rb") as f:
            if b"git-lfs" in f.read(128):
                raise ValueError(
                    f"{model_path.name} は Git LFS ポインタファイルです。実際のONNXモデルをアップロードしてください。"
                )

    @staticmethod
    @st.cache_resource(show_spinner="AIモデルを読み込んでいます...")
    def load_models() -> Tuple[YOLO, AutoImageProcessor, AutoModelForDepthEstimation]:
        onnx_path = SecurityUtils.safe_resolve_path(CONFIG.BASE_DIR, CONFIG.YOLO_MODEL_REL_PATH)
        InferenceEngine._validate_onnx_file(onnx_path)
        yolo_model = YOLO(str(onnx_path), task="detect")

        processor = AutoImageProcessor.from_pretrained(CONFIG.DEPTH_MODEL_ID)
        depth_model = AutoModelForDepthEstimation.from_pretrained(CONFIG.DEPTH_MODEL_ID)
        depth_model.eval()
        return yolo_model, processor, depth_model

    @staticmethod
    def estimate_normalized_depth(
        image_rgb: np.ndarray,
        processor: AutoImageProcessor,
        depth_model: AutoModelForDepthEstimation,
    ) -> np.ndarray:
        inputs = processor(images=Image.fromarray(image_rgb), return_tensors="pt")
        with torch.no_grad():
            predicted_depth = depth_model(**inputs).predicted_depth

        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=image_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

        d_min, d_max = float(prediction.min()), float(prediction.max())
        if d_max - d_min < 1e-6:
            return np.zeros_like(prediction, dtype=np.float32)
        return ((prediction - d_min) / (d_max - d_min)).astype(np.float32)


class VisualRenderer:
    """ROIプレビュー・高精細検出画像・紫テーマレーダーチャート・推移グラフの描画を担当"""

    @staticmethod
    def render_roi_preview(
        image_rgb: np.ndarray,
        y_range: Tuple[int, int],
        x_range: Tuple[int, int],
    ) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        y1, y2 = int(h * y_range[0] / 100.0), int(h * y_range[1] / 100.0)
        x1, x2 = int(w * x_range[0] / 100.0), int(w * x_range[1] / 100.0)

        overlay = (image_rgb * 0.35).astype(np.uint8)
        overlay[y1:y2, x1:x2] = image_rgb[y1:y2, x1:x2]
        thickness = max(2, min(h, w) // 180)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (168, 85, 247), thickness)
        return overlay

    @staticmethod
    def _classify_fruit_color_bgr(length_cm: float) -> Tuple[Tuple[int, int, int], str]:
        if length_cm <= CONFIG.SMALL_MAX_CM:
            return (0, 220, 0), "Small"
        if length_cm <= CONFIG.MEDIUM_MAX_CM:
            return (0, 200, 255), "Medium"
        return (0, 0, 255), "Large"

    @classmethod
    def render_detection_canvas(
        cls,
        cropped_rgb: np.ndarray,
        detections: List[DetectionItem],
    ) -> np.ndarray:
        """1280x960固定キャンバスへ画像を配置し、枠・ラベルを高解像度で描画する"""
        cw, ch = CONFIG.CANVAS_WIDTH, CONFIG.CANVAS_HEIGHT
        src_h, src_w = cropped_rgb.shape[:2]

        scale = min(cw / src_w, ch / src_h)
        new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
        resized = cv2.resize(cropped_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

        canvas = np.full((ch, cw, 3), 24, dtype=np.uint8)
        pad_x, pad_y = (cw - new_w) // 2, (ch - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale, thickness = 0.72, 2

        for det in detections:
            x1 = int(round(det.x1 * scale)) + pad_x
            y1 = int(round(det.y1 * scale)) + pad_y
            x2 = int(round(det.x2 * scale)) + pad_x
            y2 = int(round(det.y2 * scale)) + pad_y

            if det.label == "eggplant":
                color_bgr, rank = cls._classify_fruit_color_bgr(det.length_cm)
                text = f"eggplant {det.length_cm:.1f}cm ({rank})"
            else:
                color_bgr = (255, 160, 220)
                text = f"{det.label} {det.conf:.2f}"

            cv2.rectangle(canvas_bgr, (x1, y1), (x2, y2), color_bgr, 3)

            (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            label_y1 = max(0, y1 - th - baseline - 8)
            label_y2 = label_y1 + th + baseline + 8
            label_x2 = min(cw, x1 + tw + 10)

            cv2.rectangle(canvas_bgr, (x1, label_y1), (label_x2, label_y2), color_bgr, -1)
            cv2.putText(
                canvas_bgr,
                text,
                (x1 + 5, label_y2 - baseline - 4),
                font,
                font_scale,
                (0, 0, 0),
                thickness,
                cv2.LINE_AA,
            )

        return cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def render_radar_chart(leaf_pct: float, flower_count: int, fruit_count: int) -> plt.Figure:
        categories = ["葉面積率 (%)", "花数 (×10)", "果実数 (×10)"]
        values = [leaf_pct, flower_count * 10.0, fruit_count * 10.0]

        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        values_plot = values + values[:1]
        min_plot = list(CONFIG.OPTIMAL_MIN) + [CONFIG.OPTIMAL_MIN[0]]
        max_plot = list(CONFIG.OPTIMAL_MAX) + [CONFIG.OPTIMAL_MAX[0]]

        fig, ax = plt.subplots(figsize=(5.2, 5.2), subplot_kw={"polar": True})
        fig.patch.set_facecolor(COLORS.BG_LIGHT)
        ax.set_facecolor(COLORS.BG_LIGHT)

        ax.plot(angles, max_plot, color=COLORS.LINE_OPTIMAL_MAX, linewidth=1.2, linestyle="--", label="適正上限")
        ax.plot(angles, min_plot, color=COLORS.LINE_OPTIMAL_MIN, linewidth=1.2, linestyle="--", label="適正下限")
        ax.fill_between(angles, min_plot, max_plot, color=COLORS.FILL_OPTIMAL, alpha=0.35, label="適正範囲")

        ax.plot(angles, values_plot, color=COLORS.LINE_CURRENT, linewidth=2.6, marker="o", label="現在値")
        ax.fill(angles, values_plot, color=COLORS.FILL_CURRENT, alpha=0.55)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=10, color=COLORS.TEXT_DARK, fontweight="bold")
        ax.set_ylim(0, 110)
        ax.yaxis.grid(True, color=COLORS.FILL_OPTIMAL, linestyle="-", linewidth=0.9)
        ax.xaxis.grid(True, color=COLORS.FILL_OPTIMAL, linestyle="-", linewidth=0.9)
        ax.tick_params(axis="y", colors=COLORS.LINE_CURRENT, labelsize=8)
        ax.spines["polar"].set_color(COLORS.LINE_OPTIMAL_MAX)

        ax.set_title("生育ステータス", fontsize=13, fontweight="bold", color=COLORS.TITLE, pad=16)
        ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), fontsize=8, frameon=True)
        fig.tight_layout()
        return fig

    @staticmethod
    def render_trend_chart(df: pd.DataFrame) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(8.0, 3.6))
        x_labels = df["日時"].astype(str).tolist()
        ax.plot(x_labels, df["葉面積率(%)"], marker="o", color=COLORS.TREND_LEAF, label="葉面積率(%)")
        ax.plot(x_labels, df["果実数"] * 10, marker="s", color=COLORS.TREND_FRUIT, label="果実数(×10)")
        ax.plot(x_labels, df["花数"] * 10, marker="^", color=COLORS.TREND_FLOWER, label="花数(×10)")
        ax.set_title("時系列推移", fontsize=11, fontweight="bold", color=COLORS.TEXT_DARK)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig


class AnalysisService:
    """切り抜き・深度マスク・HSV葉面積計算・YOLO検出・CSVレコード生成を統括"""

    @staticmethod
    def _crop_image(
        image_rgb: np.ndarray,
        y_range: Tuple[int, int],
        x_range: Tuple[int, int],
    ) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        y1, y2 = int(h * y_range[0] / 100.0), int(h * y_range[1] / 100.0)
        x1, x2 = int(w * x_range[0] / 100.0), int(w * x_range[1] / 100.0)
        if y2 <= y1 or x2 <= x1:
            raise ValueError("切り取り範囲が不正です。開始位置が終了位置より小さくなるように調整してください。")
        return image_rgb[y1:y2, x1:x2]

    @staticmethod
    def _compute_leaf_area_pct(
        cropped_rgb: np.ndarray,
        fg_mask: np.ndarray,
        hsv_min: Tuple[int, int, int],
        hsv_max: Tuple[int, int, int],
    ) -> float:
        hsv_img = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2HSV)
        leaf_mask = cv2.inRange(hsv_img, np.array(hsv_min, dtype=np.uint8), np.array(hsv_max, dtype=np.uint8)) > 0
        valid_pixels = int(np.sum(fg_mask))
        if valid_pixels == 0:
            return 0.0
        leaf_pixels = int(np.sum(leaf_mask & fg_mask))
        return leaf_pixels / valid_pixels * 100.0

    @staticmethod
    def _extract_detections(
        yolo_model: YOLO,
        cropped_rgb: np.ndarray,
        depth_map: np.ndarray,
        depth_thresh: float,
        px_per_cm: float,
    ) -> Tuple[List[DetectionItem], List[float], int, int, int, int]:
        results = yolo_model.predict(source=cropped_rgb, device="cpu", verbose=False)
        names = yolo_model.names

        detections: List[DetectionItem] = []
        fruit_lengths: List[float] = []
        flower_count = small_cnt = medium_cnt = large_cnt = 0

        if not results or len(results[0].boxes) == 0:
            return detections, fruit_lengths, flower_count, small_cnt, medium_cnt, large_cnt

        img_h, img_w = cropped_rgb.shape[:2]
        for box in results[0].boxes:
            bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy().tolist()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = str(names.get(cls_id, cls_id))

            cx = min(max(int((bx1 + bx2) / 2), 0), img_w - 1)
            cy = min(max(int((by1 + by2) / 2), 0), img_h - 1)
            if depth_map[cy, cx] < depth_thresh:
                continue

            if label == "eggplant":
                length_cm = max(bx2 - bx1, by2 - by1) / max(px_per_cm, 1e-3)
                fruit_lengths.append(length_cm)
                if length_cm <= CONFIG.SMALL_MAX_CM:
                    small_cnt += 1
                elif length_cm <= CONFIG.MEDIUM_MAX_CM:
                    medium_cnt += 1
                else:
                    large_cnt += 1
                detections.append(DetectionItem(label, conf, bx1, by1, bx2, by2, length_cm))
            elif label == "flower":
                flower_count += 1
                detections.append(DetectionItem(label, conf, bx1, by1, bx2, by2))

        return detections, fruit_lengths, flower_count, small_cnt, medium_cnt, large_cnt

    @staticmethod
    def _build_record(
        params: AnalysisParams,
        leaf_pct: float,
        flower_count: int,
        fruit_count: int,
        avg_length_cm: float,
        small_cnt: int,
        medium_cnt: int,
        large_cnt: int,
    ) -> Dict[str, Any]:
        return {
            "日時": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "圃場名": SecurityUtils.sanitize_text(params.field_name) or "未設定",
            "画像名": SecurityUtils.sanitize_filename(params.image_name),
            "切り取り_上(%)": int(params.y_range[0]),
            "切り取り_下(%)": int(params.y_range[1]),
            "切り取り_左(%)": int(params.x_range[0]),
            "切り取り_右(%)": int(params.x_range[1]),
            "深度閾値": round(float(params.depth_thresh), 2),
            "HSV_H最小": int(params.hsv_min[0]),
            "HSV_H最大": int(params.hsv_max[0]),
            "HSV_S最小": int(params.hsv_min[1]),
            "HSV_S最大": int(params.hsv_max[1]),
            "HSV_V最小": int(params.hsv_min[2]),
            "HSV_V最大": int(params.hsv_max[2]),
            "1cmあたりピクセル数": round(float(params.px_per_cm), 2),
            "葉面積率(%)": round(leaf_pct, 1),
            "花数": flower_count,
            "果実数": fruit_count,
            "果実平均長(cm)": round(avg_length_cm, 1),
            "Small(<=10cm)": small_cnt,
            "Medium(<=15cm)": medium_cnt,
            "Large(>15cm)": large_cnt,
        }

    @classmethod
    def run_analysis(cls, params: AnalysisParams) -> AnalysisResult:
        if params.image is None:
            raise ValueError("解析する画像が指定されていません。")

        yolo_model, processor, depth_model = InferenceEngine.load_models()
        cropped_rgb = cls._crop_image(np.array(params.image), params.y_range, params.x_range)

        depth_map = InferenceEngine.estimate_normalized_depth(cropped_rgb, processor, depth_model)
        fg_mask = depth_map >= params.depth_thresh
        leaf_pct = cls._compute_leaf_area_pct(cropped_rgb, fg_mask, params.hsv_min, params.hsv_max)

        detections, fruit_lengths, flower_count, small_cnt, medium_cnt, large_cnt = cls._extract_detections(
            yolo_model, cropped_rgb, depth_map, params.depth_thresh, params.px_per_cm
        )

        rendered_canvas = VisualRenderer.render_detection_canvas(cropped_rgb, detections)
        fruit_count = len(fruit_lengths)
        avg_length_cm = float(np.mean(fruit_lengths)) if fruit_lengths else 0.0

        record = cls._build_record(
            params, leaf_pct, flower_count, fruit_count, avg_length_cm, small_cnt, medium_cnt, large_cnt
        )

        return AnalysisResult(
            canvas=rendered_canvas,
            leaf_pct=leaf_pct,
            flower_count=flower_count,
            fruit_count=fruit_count,
            avg_length_cm=avg_length_cm,
            small_cnt=small_cnt,
            medium_cnt=medium_cnt,
            large_cnt=large_cnt,
            record=record,
        )

    @staticmethod
    def build_result_dataframe(
        current_record: Dict[str, Any],
        past_df: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        current_df = pd.DataFrame([current_record])
        combined = pd.concat([past_df, current_df], ignore_index=True) if past_df is not None and not past_df.empty else current_df
        return SecurityUtils.sanitize_dataframe_for_csv(combined)

    @staticmethod
    def build_csv_filename(image_name: str) -> str:
        image_stem = SecurityUtils.sanitize_filename(Path(image_name).stem)
        return f"{image_stem}_解析結果.csv"


def render_input_panel() -> AnalysisParams:
    st.subheader("1. 入力・切り取り設定")

    field_name = st.text_input("圃場名", value="第1ハウス", max_chars=50)
    input_mode = st.radio(
        "画像ソースを選択",
        options=["画像をアップロード", "サンプル画像を使用"],
        horizontal=True,
    )

    loaded_image: Optional[Image.Image] = None
    image_name = ""

    if input_mode == "画像をアップロード":
        uploaded_file = st.file_uploader(
            "ナスの画像をアップロード",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded_file is not None:
            loaded_image, image_name = SecurityUtils.validate_and_load_image(uploaded_file)
    else:
        sample_choice = st.selectbox("サンプル画像", options=list(CONFIG.SAMPLE_IMAGE_KEYS.keys()))
        sample_stem = CONFIG.SAMPLE_IMAGE_KEYS[sample_choice]
        sample_path = SecurityUtils.resolve_existing_sample_path(sample_stem)
        if sample_path is not None:
            loaded_image = ImageOps.exif_transpose(Image.open(sample_path)).convert("RGB")
            image_name = sample_path.name
        else:
            st.warning(f"サンプル画像が見つかりません（{sample_stem}）。画像をアップロードしてご利用ください。")

    preview_slot = st.empty()
    y_range = st.slider("上下切り取り範囲 (%)", min_value=0, max_value=100, value=(10, 90))
    x_range = st.slider("左右切り取り範囲 (%)", min_value=0, max_value=100, value=(10, 90))

    if loaded_image is not None:
        roi_preview = VisualRenderer.render_roi_preview(np.array(loaded_image), y_range, x_range)
        preview_slot.image(roi_preview, caption=f"切り取りプレビュー ({image_name})", use_container_width=True)

    with st.expander("⚙ 詳細設定（深度・HSV・サイズ基準・過去CSV）", expanded=False):
        depth_thresh = st.slider("深度閾値（手前のみ抽出）", min_value=0.0, max_value=1.0, value=0.35, step=0.05)

        col_h1, col_h2 = st.columns(2)
        with col_h1:
            h_min = st.number_input("HSV H最小", min_value=0, max_value=179, value=30)
            s_min = st.number_input("HSV S最小", min_value=0, max_value=255, value=40)
            v_min = st.number_input("HSV V最小", min_value=0, max_value=255, value=30)
        with col_h2:
            h_max = st.number_input("HSV H最大", min_value=0, max_value=179, value=95)
            s_max = st.number_input("HSV S最大", min_value=0, max_value=255, value=255)
            v_max = st.number_input("HSV V最大", min_value=0, max_value=255, value=255)

        px_per_cm = st.number_input("1cmあたりのピクセル数", min_value=1.0, max_value=200.0, value=18.0, step=0.5)
        past_csv_file = st.file_uploader("過去の解析CSV（任意）", type=["csv"])

    run_clicked = st.button("解析を実行", type="primary", use_container_width=True)

    return AnalysisParams(
        field_name=field_name,
        image=loaded_image,
        image_name=image_name,
        y_range=y_range,
        x_range=x_range,
        depth_thresh=float(depth_thresh),
        hsv_min=(int(h_min), int(s_min), int(v_min)),
        hsv_max=(int(h_max), int(s_max), int(v_max)),
        px_per_cm=float(px_per_cm),
        past_csv_file=past_csv_file,
        run_clicked=run_clicked,
    )


def render_output_panel(params: AnalysisParams) -> None:
    st.subheader("2. 解析結果・ステータス")

    if not params.run_clicked:
        st.info("左側のパネルで画像と切り取り範囲を設定し、「解析を実行」を押してください。")
        return

    if params.image is None:
        st.warning("解析する画像を選択またはアップロードしてください。")
        return

    past_df = SecurityUtils.validate_and_load_csv(params.past_csv_file) if params.past_csv_file is not None else None

    with st.spinner("解析を実行中..."):
        res = AnalysisService.run_analysis(params)

    st.image(
        res.canvas,
        caption="検出結果（緑: 10cm以下 / 黄: 10〜15cm / 赤: 15cm超）",
        use_container_width=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("葉面積率", f"{res.leaf_pct:.1f} %")
    m2.metric("花数", f"{res.flower_count} 個")
    m3.metric("果実数", f"{res.fruit_count} 本")
    m4.metric("平均果実長", f"{res.avg_length_cm:.1f} cm")

    radar_fig = VisualRenderer.render_radar_chart(res.leaf_pct, res.flower_count, res.fruit_count)
    st.pyplot(radar_fig, use_container_width=True)
    plt.close(radar_fig)

    out_df = AnalysisService.build_result_dataframe(res.record, past_df)
    st.dataframe(out_df, use_container_width=True)

    csv_bytes = out_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="解析結果をCSVでダウンロード",
        data=csv_bytes,
        file_name=AnalysisService.build_csv_filename(params.image_name),
        mime="text/csv",
        use_container_width=True,
    )

    if len(out_df) >= 2:
        trend_fig = VisualRenderer.render_trend_chart(out_df)
        st.pyplot(trend_fig, use_container_width=True)
        plt.close(trend_fig)


def main() -> None:
    st.set_page_config(
        page_title=CONFIG.APP_TITLE,
        page_icon=CONFIG.APP_ICON,
        layout="wide",
    )
    st.title(f"{CONFIG.APP_ICON} {CONFIG.APP_TITLE}")

    col_in, col_out = st.columns([5, 6], gap="large")

    try:
        with col_in:
            params = render_input_panel()
        with col_out:
            render_output_panel(params)
    except ValueError as ve:
        logger.warning("入力検証エラー: %s", ve)
        st.error(f"入力エラー: {ve}")
    except (FileNotFoundError, PermissionError) as fe:
        logger.error("ファイルアクセスエラー: %s", fe)
        st.error(f"ファイルエラー: {fe}")
    except Exception:
        logger.exception("解析処理中に予期しないエラーが発生しました。")
        st.error("処理中にエラーが発生しました。入力データやモデルファイルの状態を確認してください。")


if __name__ == "__main__":
    main()
