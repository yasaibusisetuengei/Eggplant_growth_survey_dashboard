import io
import logging
import re
import datetime
from dataclasses import dataclass
from datetime import timezone, timedelta
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
from PIL import Image, UnidentifiedImageError
from transformers import pipeline
from ultralytics import YOLO

try:
    import matplotlib_fontja  # noqa: F401
except ImportError:
    try:
        import japanize_matplotlib  # noqa: F401
    except ImportError:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

# ==========================================
# 0. ログ・画像上限・ページ設定
# ==========================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# デコンプレッションボム（巨大展開画像によるメモリ枯渇）対策
Image.MAX_IMAGE_PIXELS = 25_000_000

st.set_page_config(
    page_title="ナス栽培状況解析アプリデモ",
    page_icon="🍆",
    layout="wide",
)


# ==========================================
# 1. 設定・データ構造
# ==========================================
class UserInputError(ValueError):
    """ユーザーに表示してよい安全な入力エラー"""


class AppConfig:
    BASE_DIR = Path(__file__).resolve().parent
    PROJECT_DIR = "Eggplant_growth_survey_dashboard"
    DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
    YOLO_MODEL_PATH = "model/eggplant_model_20261209.onnx"
    DEVICE = 0 if torch.cuda.is_available() else -1

    CONF_THRESHOLD = 0.25
    NMS_THRESHOLD = 0.45

    MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB
    MAX_CSV_BYTES = 5 * 1024 * 1024     # 5 MB
    MAX_CSV_ROWS = 10_000
    MAX_FIELD_NAME_LEN = 50
    EXPECTED_CSV_COLS = ("日時", "圃場名", "葉面積(%)", "花", "実")

    RENDER_WIDTH = 1280
    RENDER_HEIGHT = 960

    MASK_BLUE_BGR = (255, 100, 0)
    OVERLAY_ALPHA = 0.5
    BOX_FLOWER_BGR = (0, 255, 255)
    SIZE_STYLES = (
        (10.0, "Small", (0, 220, 0), (0, 0, 0)),
        (15.0, "Medium", (0, 200, 255), (0, 0, 0)),
        (float("inf"), "Large", (0, 0, 255), (255, 255, 255)),
    )

    CLASSES = ("eggplant", "flower")
    OPTIMAL_RANGE = {"min": (20, 10, 20), "max": (95, 90, 60)}

    DEFAULT_ROI = (10, 90, 10, 90)
    DEFAULT_DEPTH_THRESH = 200
    DEFAULT_HSV_MIN = (30, 10, 0)
    DEFAULT_HSV_MAX = (90, 255, 255)
    DEFAULT_PIXEL_PER_CM = 25.0

    SAMPLE_IMAGES = (
        f"{PROJECT_DIR}/sample/eggplant_1.jpg",
        f"{PROJECT_DIR}/sample/eggplant_2.jpg",
    )


@dataclass(frozen=True)
class AnalysisParams:
    field_name: str
    roi_top: int
    roi_bottom: int
    roi_left: int
    roi_right: int
    depth_thresh: int
    hsv_min: Tuple[int, int, int]
    hsv_max: Tuple[int, int, int]
    pixel_per_cm: float


@dataclass
class AnalysisResult:
    result_image: np.ndarray
    radar_chart: np.ndarray
    summary: str
    csv_bytes: bytes


# ==========================================
# 2. セキュリティ・入力検証ユーティリティ
# ==========================================
class SecurityUtils:
    _CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
    _FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

    @staticmethod
    def resolve_safe_path(raw_path: str) -> Optional[Path]:
        """BASE_DIR 配下の通常ファイルのみを許可（パストラバーサル・外部リンク防止）"""
        base = AppConfig.BASE_DIR.resolve()
        candidates = [
            base / raw_path,
            base / raw_path.removeprefix(f"{AppConfig.PROJECT_DIR}/"),
            base / AppConfig.PROJECT_DIR / raw_path,
        ]
        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=True)
                if resolved.is_relative_to(base) and resolved.is_file():
                    return resolved
            except OSError:
                continue
        return None

    @classmethod
    def sanitize_text(cls, value: str, max_len: int = AppConfig.MAX_FIELD_NAME_LEN) -> str:
        cleaned = cls._CONTROL_CHARS_RE.sub("", value or "").strip()
        return cleaned[:max_len]

    @classmethod
    def sanitize_csv_cell(cls, value: object) -> str:
        text = cls.sanitize_text(str(value), max_len=100)
        if text.startswith(cls._FORMULA_PREFIXES):
            return "'" + text
        return text

    @staticmethod
    def load_validated_image(uploaded_file) -> np.ndarray:
        raw_bytes = uploaded_file.getvalue()
        if len(raw_bytes) > AppConfig.MAX_IMAGE_BYTES:
            raise UserInputError("画像ファイルサイズが大きすぎます（上限 15MB）。")
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                w, h = img.size
                if w * h > Image.MAX_IMAGE_PIXELS:
                    raise UserInputError("画像の解像度が上限を超えています。")
                return np.array(img.convert("RGB"))
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as e:
            logger.warning("Invalid image upload: %s", e)
            raise UserInputError("有効な画像ファイル（JPG / PNG / WebP）を指定してください。") from e

    @classmethod
    def load_validated_csv(cls, csv_file) -> pd.DataFrame:
        raw_bytes = csv_file.getvalue()
        if len(raw_bytes) > AppConfig.MAX_CSV_BYTES:
            raise UserInputError("CSV ファイルサイズが大きすぎます（上限 5MB）。")
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), nrows=AppConfig.MAX_CSV_ROWS)
        except Exception as e:
            logger.warning("Invalid CSV upload: %s", e)
            raise UserInputError("CSV ファイルの読み込みに失敗しました。形式を確認してください。") from e

        missing = [col for col in AppConfig.EXPECTED_CSV_COLS if col not in df.columns]
        if missing:
            raise UserInputError(f"CSV の列形式が不正です（不足列: {', '.join(missing)}）。")

        df = df[list(AppConfig.EXPECTED_CSV_COLS)].copy()
        df["圃場名"] = df["圃場名"].map(cls.sanitize_csv_cell)
        return df


# ==========================================
# 3. 推論エンジン
# ==========================================
class InferenceEngine:
    def __init__(self):
        self.depth_pipe = pipeline(
            "depth-estimation",
            model=AppConfig.DEPTH_MODEL_ID,
            device=AppConfig.DEVICE,
        )
        self.detector: Optional[YOLO] = None
        self.active_detector = False
        self.detector_status_msg = ""
        self._init_detector()

    def _init_detector(self) -> None:
        try:
            model_path = SecurityUtils.resolve_safe_path(AppConfig.YOLO_MODEL_PATH)
            if model_path is None:
                raise FileNotFoundError("ONNX model file not found in safe directory.")
            self._validate_onnx_file(model_path)
            self.detector = YOLO(str(model_path), task="detect")
            self.active_detector = True
        except Exception as e:
            logger.exception("Detector initialization failed")
            self.detector_status_msg = "検出モデルを読み込めませんでした。管理者にお問い合わせください。"
            if isinstance(e, ValueError):
                self.detector_status_msg = str(e)

    @staticmethod
    def _validate_onnx_file(path: Path) -> None:
        size = path.stat().st_size
        if size == 0:
            raise ValueError("検出モデルファイルが空です。")
        with path.open("rb") as f:
            if b"git-lfs" in f.read(64):
                raise ValueError("検出モデルファイルが Git LFS ポインタのままです。実体ファイルを配置してください。")

    def get_depth(self, img_rgb: np.ndarray) -> np.ndarray:
        h, w = img_rgb.shape[:2]
        with torch.no_grad():
            pred = self.depth_pipe(Image.fromarray(img_rgb))["predicted_depth"]
        raw = pred.squeeze().detach().cpu().numpy() if isinstance(pred, torch.Tensor) else np.squeeze(np.array(pred))
        norm = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.resize(norm, (w, h), interpolation=cv2.INTER_LANCZOS4)

    def detect_objects(self, img_rgb: np.ndarray, roi: Tuple[int, int, int, int]) -> List[Dict]:
        if not self.active_detector or self.detector is None:
            return []
        ry1, ry2, rx1, rx2 = roi
        predictions = self.detector.predict(
            source=Image.fromarray(img_rgb),
            conf=AppConfig.CONF_THRESHOLD,
            iou=AppConfig.NMS_THRESHOLD,
            device="cpu",
            verbose=False,
        )

        detections: List[Dict] = []
        for result in predictions:
            for box in result.boxes:
                cls_id = int(box.cls)
                label = AppConfig.CLASSES[cls_id] if cls_id < len(AppConfig.CLASSES) else "eggplant"
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                bw, bh = x2 - x1, y2 - y1
                xc, yc = x1 + bw // 2, y1 + bh // 2
                if rx1 <= xc <= rx2 and ry1 <= yc <= ry2:
                    detections.append({"box": [x1, y1, bw, bh], "class_id": cls_id, "label": label})
        return detections


@st.cache_resource
def load_engine() -> InferenceEngine:
    return InferenceEngine()


# ==========================================
# 4. 画像・グラフ描画
# ==========================================
class VisualRenderer:
    @staticmethod
    def fit_to_canvas(
        img: np.ndarray,
        target_w: int = AppConfig.RENDER_WIDTH,
        target_h: int = AppConfig.RENDER_HEIGHT,
    ) -> Tuple[np.ndarray, float, int, int]:
        h, w = img.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas = np.full((target_h, target_w, 3), 240, dtype=np.uint8)
        x_off = (target_w - new_w) // 2
        y_off = (target_h - new_h) // 2
        canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
        return canvas, scale, x_off, y_off

    @staticmethod
    def render_roi_preview(img_rgb: np.ndarray, t: int, b: int, l: int, r: int) -> np.ndarray:
        h, w = img_rgb.shape[:2]
        y1, y2 = int(h * t / 100), int(h * b / 100)
        x1, x2 = int(w * l / 100), int(w * r / 100)

        preview = img_rgb.copy()
        if y1 < y2 and x1 < x2:
            dimmed = (preview * 0.45).astype(np.uint8)
            dimmed[y1:y2, x1:x2] = preview[y1:y2, x1:x2]
            preview = dimmed

        hi_canvas, scale, x_off, y_off = VisualRenderer.fit_to_canvas(preview)
        if y1 < y2 and x1 < x2:
            cv2.rectangle(
                hi_canvas,
                (int(x1 * scale) + x_off, int(y1 * scale) + y_off),
                (int(x2 * scale) + x_off, int(y2 * scale) + y_off),
                (0, 220, 0),
                4,
            )
        return hi_canvas

    @staticmethod
    def _style_for_size(length_cm: float) -> Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]:
        for limit, tag, box_color, text_color in AppConfig.SIZE_STYLES:
            if length_cm <= limit:
                return tag, box_color, text_color
        return "Large", (0, 0, 255), (255, 255, 255)

    @staticmethod
    def render_detections(
        canvas_bgr: np.ndarray,
        dets: List[Dict],
        pixel_per_cm: float,
        roi: Tuple[int, int, int, int],
    ) -> np.ndarray:
        hi_bgr, scale, x_off, y_off = VisualRenderer.fit_to_canvas(canvas_bgr)
        ry1, ry2, rx1, rx2 = roi
        cv2.rectangle(
            hi_bgr,
            (int(rx1 * scale) + x_off, int(ry1 * scale) + y_off),
            (int(rx2 * scale) + x_off, int(ry2 * scale) + y_off),
            (255, 255, 255),
            3,
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale, text_thick, box_thick, pad = 0.85, 2, 4, 6
        fruit_idx = 1

        for d in dets:
            x, y, bw, bh = d["box"]
            if d["label"] == "eggplant":
                length_cm = max(bw, bh) / pixel_per_cm
                tag, color, text_color = VisualRenderer._style_for_size(length_cm)
                label_txt = f"{tag} #{fruit_idx} ({length_cm:.1f}cm)"
                fruit_idx += 1
            else:
                color = AppConfig.BOX_FLOWER_BGR
                text_color = (0, 0, 0)
                label_txt = d["label"].upper()

            dx, dy = int(x * scale) + x_off, int(y * scale) + y_off
            dbw, dbh = max(1, int(bw * scale)), max(1, int(bh * scale))
            cv2.rectangle(hi_bgr, (dx, dy), (dx + dbw, dy + dbh), color, box_thick)

            (tw, th), baseline = cv2.getTextSize(label_txt, font, font_scale, text_thick)
            tag_top = max(0, dy - th - pad * 2)
            tag_bottom = tag_top + th + pad * 2
            tag_right = min(AppConfig.RENDER_WIDTH, dx + tw + pad * 2)
            cv2.rectangle(hi_bgr, (dx, tag_top), (tag_right, tag_bottom), color, -1)
            cv2.putText(
                hi_bgr,
                label_txt,
                (dx + pad, tag_bottom - pad - baseline // 2),
                font,
                font_scale,
                text_color,
                text_thick,
                cv2.LINE_AA,
            )

        return cv2.cvtColor(hi_bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def render_radar_chart(leaf: float, flow: int, fruit: int) -> np.ndarray:
        labels = ["葉面積(%)", "花数(×10個)", "実数(×10個)"]
        data = [leaf, min(flow * 10, 100), min(fruit * 10, 100)]
        angles = np.linspace(0, 2 * np.pi, 3, endpoint=False).tolist()
        data += data[:1]
        angles += angles[:1]

        opt = AppConfig.OPTIMAL_RANGE
        o_min = list(opt["min"]) + [opt["min"][0]]
        o_max = list(opt["max"]) + [opt["max"][0]]

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})
        ax.fill(angles, o_max, color="#D8B4FE", alpha=0.45, label="適正範囲")
        ax.fill(angles, o_min, color="white", alpha=1.0)
        ax.plot(angles, data, color="#6B21A8", linewidth=3, marker="o", markersize=8, label="現在の状態")
        ax.grid(color="#E9D5FF", linestyle="--", linewidth=1)
        ax.spines["polar"].set_color("#C084FC")
        ax.legend(loc="lower right", bbox_to_anchor=(1.3, -0.1), fontsize="large")
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=14)
        ax.set_ylim(0, 100)

        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"))


# ==========================================
# 5. 解析・レポート生成サービス
# ==========================================
class AnalysisService:
    @staticmethod
    def _evaluate_metric(
        value: float,
        min_val: float,
        max_val: float,
        name: str,
        unit: str,
        excess_action: str,
        deficit_action: str,
        is_int: bool = False,
    ) -> str:
        if value > max_val:
            diff = int(value - max_val) if is_int else f"{value - max_val:.1f}"
            return f"{name}が多すぎます。適正範囲まで{diff}{unit}{excess_action}"
        if value < min_val:
            return f"{name}が少ないです。{deficit_action}".rstrip()
        return f"{name}は適正範囲内です。"

    @staticmethod
    def _build_csv_bytes(field_name: str, leaf: float, flow: int, fruit: int, prev_csv_file) -> bytes:
        jst = timezone(timedelta(hours=+9))
        now = datetime.datetime.now(jst).strftime("%Y-%m-%d %H:%M:%S")
        safe_field = SecurityUtils.sanitize_csv_cell(field_name)
        new_row = pd.DataFrame({
            "日時": [now],
            "圃場名": [safe_field],
            "葉面積(%)": [round(leaf, 2)],
            "花": [flow],
            "実": [fruit],
        })
        if prev_csv_file is not None:
            prev_df = SecurityUtils.load_validated_csv(prev_csv_file)
            df = pd.concat([prev_df, new_row], ignore_index=True)
        else:
            df = new_row
        return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")

    @classmethod
    def run(
        cls,
        engine: InferenceEngine,
        img_rgb: np.ndarray,
        params: AnalysisParams,
        prev_csv_file,
    ) -> AnalysisResult:
        if params.pixel_per_cm <= 0:
            raise UserInputError("1cmあたりのピクセル数は 0 より大きい値を指定してください。")

        h, w = img_rgb.shape[:2]
        y1, y2 = int(h * params.roi_top / 100), int(h * params.roi_bottom / 100)
        x1, x2 = int(w * params.roi_left / 100), int(w * params.roi_right / 100)
        if y1 >= y2 or x1 >= x2:
            raise UserInputError("切り取り範囲（上下・左右）を正しく設定してください。")

        roi = (y1, y2, x1, x2)
        depth = engine.get_depth(img_rgb)
        dets = engine.detect_objects(img_rgb, roi)

        canvas = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        c_depth, c_bgr = depth[y1:y2, x1:x2], canvas[y1:y2, x1:x2]
        mask_d = cv2.threshold(c_depth, 255 - params.depth_thresh, 255, cv2.THRESH_BINARY)[1]
        hsv = cv2.cvtColor(cv2.cvtColor(c_bgr, cv2.COLOR_BGR2RGB), cv2.COLOR_RGB2HSV)
        mask_c = cv2.inRange(hsv, np.array(params.hsv_min), np.array(params.hsv_max))
        leaf_mask = cv2.bitwise_and(mask_c, mask_d)

        blue_bg = np.full_like(c_bgr, AppConfig.MASK_BLUE_BGR)
        canvas[y1:y2, x1:x2] = np.where(
            leaf_mask[:, :, None] == 255,
            c_bgr,
            cv2.addWeighted(c_bgr, 1 - AppConfig.OVERLAY_ALPHA, blue_bg, AppConfig.OVERLAY_ALPHA, 0),
        )

        res_img = VisualRenderer.render_detections(canvas, dets, params.pixel_per_cm, roi)
        leaf_pct = (cv2.countNonZero(leaf_mask) / leaf_mask.size) * 100 if leaf_mask.size > 0 else 0.0
        flowers = sum(1 for d in dets if d["class_id"] == 1)
        fruits = sum(1 for d in dets if d["class_id"] == 0)

        res_chart = VisualRenderer.render_radar_chart(leaf_pct, flowers, fruits)

        opt = AppConfig.OPTIMAL_RANGE
        comments = [
            cls._evaluate_metric(leaf_pct, opt["min"][0], opt["max"][0], "葉面積", "％", "摘葉してください", "摘葉は控えてください。"),
            cls._evaluate_metric(flowers, opt["min"][1] / 10, opt["max"][1] / 10, "花の数", "個", "摘花してください", "", is_int=True),
            cls._evaluate_metric(fruits, opt["min"][2] / 10, opt["max"][2] / 10, "実の数", "個", "摘果してください", "", is_int=True),
        ]

        display_field = SecurityUtils.sanitize_text(params.field_name) or "未指定"
        summary = (
            f"圃場名：{display_field}\n"
            f"葉面積率：{leaf_pct:.1f}％ 花の数：{flowers}個 実の数：{fruits}個\n"
            f"【コメント】\n" + "\n".join(comments)
        )
        if not engine.active_detector:
            summary += f"\n\n⚠️ {engine.detector_status_msg}"

        csv_bytes = cls._build_csv_bytes(display_field, leaf_pct, flowers, fruits, prev_csv_file)
        return AnalysisResult(res_img, res_chart, summary, csv_bytes)


# ==========================================
# 6. Streamlit UI
# ==========================================
def render_input_panel() -> Tuple[Optional[np.ndarray], AnalysisParams, object, bool]:
    field_name = st.text_input(
        "圃場名",
        value="",
        max_chars=AppConfig.MAX_FIELD_NAME_LEN,
        placeholder="例: 第1ハウス",
    )

    uploaded_img = st.file_uploader("撮影画像をアップロード", type=["jpg", "jpeg", "png", "webp"])

    sample_map: Dict[str, Path] = {}
    for raw_sample in AppConfig.SAMPLE_IMAGES:
        resolved = SecurityUtils.resolve_safe_path(raw_sample)
        if resolved is not None:
            sample_map[resolved.name] = resolved

    selected_sample_path: Optional[Path] = None
    if sample_map:
        choice = st.selectbox("またはサンプル画像を選択", ["（選択しない）"] + list(sample_map.keys()))
        if choice in sample_map:
            selected_sample_path = sample_map[choice]

    img_source: Optional[np.ndarray] = None
    if uploaded_img is not None:
        try:
            img_source = SecurityUtils.load_validated_image(uploaded_img)
        except UserInputError as e:
            st.error(str(e))
    elif selected_sample_path is not None:
        with Image.open(selected_sample_path) as img:
            img_source = np.array(img.convert("RGB"))

    preview_slot = st.empty()

    roi_t, roi_b, roi_l, roi_r = AppConfig.DEFAULT_ROI
    sl_t, sl_b = st.slider("上下切り取り範囲 (%)", 0, 100, (roi_t, roi_b))
    sl_l, sl_r = st.slider("左右切り取り範囲 (%)", 0, 100, (roi_l, roi_r))

    with st.expander("⚙ 詳細設定（深度・HSV・サイズ基準・過去CSV）", expanded=False):
        sl_dt = st.slider("深度しきい値", 0, 255, AppConfig.DEFAULT_DEPTH_THRESH)
        h_min, s_min, v_min = AppConfig.DEFAULT_HSV_MIN
        h_max, s_max, v_max = AppConfig.DEFAULT_HSV_MAX
        sl_h1 = st.slider("H min", 0, 179, h_min)
        sl_h2 = st.slider("H max", 0, 179, h_max)
        sl_s1 = st.slider("S min", 0, 255, s_min)
        sl_s2 = st.slider("S max", 0, 255, s_max)
        sl_v1 = st.slider("V min", 0, 255, v_min)
        sl_v2 = st.slider("V max", 0, 255, v_max)
        sl_px_cm = st.slider("1cmあたりのピクセル数", 5.0, 100.0, AppConfig.DEFAULT_PIXEL_PER_CM, step=1.0)
        csv_in = st.file_uploader("過去の成長ログCSV読込（任意）", type=["csv"])

    if img_source is not None:
        if sl_t >= sl_b or sl_l >= sl_r:
            preview_slot.warning("切り取り範囲は上下・左右それぞれ幅を持たせて設定してください。")
        else:
            roi_preview = VisualRenderer.render_roi_preview(img_source, sl_t, sl_b, sl_l, sl_r)
            preview_slot.image(
                roi_preview,
                caption="入力画像プレビュー（緑枠が解析範囲）",
                use_container_width=True,
            )

    run_btn = st.button("🚀 解析実行", type="primary", use_container_width=True)
    params = AnalysisParams(
        field_name=field_name,
        roi_top=sl_t,
        roi_bottom=sl_b,
        roi_left=sl_l,
        roi_right=sl_r,
        depth_thresh=sl_dt,
        hsv_min=(sl_h1, sl_s1, sl_v1),
        hsv_max=(sl_h2, sl_s2, sl_v2),
        pixel_per_cm=sl_px_cm,
    )
    return img_source, params, csv_in, run_btn


def render_output_panel(
    engine: InferenceEngine,
    img_source: Optional[np.ndarray],
    params: AnalysisParams,
    csv_in,
    run_btn: bool,
) -> None:
    if run_btn:
        if img_source is None:
            st.warning("画像を選択またはアップロードしてください。")
        else:
            with st.spinner("解析を実行中..."):
                try:
                    st.session_state["anal_result"] = AnalysisService.run(engine, img_source, params, csv_in)
                except UserInputError as e:
                    st.warning(str(e))
                except Exception:
                    logger.exception("Unexpected error during analysis")
                    st.error("解析処理中にエラーが発生しました。入力データや設定を確認して再度お試しください。")

    result: Optional[AnalysisResult] = st.session_state.get("anal_result")
    if result is not None:
        st.image(
            result.result_image,
            caption="解析結果（緑:10cm以下 / 黄:10〜15cm / 赤:15cm超）",
            use_container_width=True,
        )
        st.image(result.radar_chart, caption="ステータス", use_container_width=True)
        st.text_area("サマリー", value=result.summary, height=150)
        st.download_button(
            label="📥 成長ログCSVダウンロード",
            data=result.csv_bytes,
            file_name="eggplant_growth_log.csv",
            mime="text/csv",
        )
    else:
        st.info("左側で画像を選択し、切り取り範囲を設定して「🚀 解析実行」を押してください。")


def main() -> None:
    st.title("🍆 ナス栽培状況解析アプリデモ")
    engine = load_engine()
    col_in, col_out = st.columns([5, 6], gap="large")
    with col_in:
        img_source, params, csv_in, run_btn = render_input_panel()
    with col_out:
        render_output_panel(engine, img_source, params, csv_in, run_btn)


if __name__ == "__main__":
    main()
