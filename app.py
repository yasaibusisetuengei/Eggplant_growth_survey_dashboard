import os
import io
import re
import datetime
from datetime import timezone, timedelta
from typing import Tuple, List, Dict

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
from PIL import Image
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
# 0. ページ設定（必ず最初に実行）
# ==========================================
st.set_page_config(
    page_title="ナス栽培状況解析アプリデモ",
    page_icon="🍆",
    layout="wide",
)


# ==========================================
# 1. アプリケーション設定
# ==========================================
class AppConfig:
    DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
    YOLO_MODEL_PATH = "model/eggplant_model_20261209.onnx"
    DEVICE = 0 if torch.cuda.is_available() else -1

    CONF_THRESHOLD = 0.25
    NMS_THRESHOLD = 0.45

    # 内部キャンバスを 1280x960 (4:3) に統一して表示崩れを防止
    RENDER_WIDTH = 1280
    RENDER_HEIGHT = 960

    COLORS = {
        "MASK_BLUE": (255, 100, 0),
        "BOX_SMALL": (0, 220, 0),     # 緑 (BGR): 10cm以下
        "BOX_MEDIUM": (0, 200, 255),  # 黄 (BGR): 10cm超〜15cm以下
        "BOX_LARGE": (0, 0, 255),     # 赤 (BGR): 15cm超
        "BOX_FLOWER": (0, 255, 255),
        "TEXT_WHITE": (0, 0, 0),
        "OVERLAY_ALPHA": 0.5,
    }
    CLASSES = ["eggplant", "flower"]
    CLASS_COLORS = [COLORS["BOX_LARGE"], COLORS["BOX_FLOWER"]]

    OPTIMAL_RANGE = {"min": [20, 10, 20], "max": [95, 90, 60]}

    DEFAULT_SETTINGS = {
        "roi": [10, 90, 10, 90],
        "depth_thresh": 200,
        "hsv_min": [30, 10, 0],
        "hsv_max": [90, 255, 255],
        "pixel_per_cm": 25.0,
    }

    SAMPLE_IMAGES = [
        "Eggplant_growth_survey_dashboard/sample/eggplant_1.jpg",
        "Eggplant_growth_survey_dashboard/sample/eggplant_2.jpg",
    ]


def _resolve_existing_path(path: str) -> str:
    if os.path.exists(path):
        return path
    alt = path.replace("Eggplant_growth_survey_dashboard/", "", 1)
    if os.path.exists(alt):
        return alt
    prefixed = os.path.join("Eggplant_growth_survey_dashboard", path)
    if os.path.exists(prefixed):
        return prefixed
    return path


def _sanitize_csv_text(val: str) -> str:
    s = str(val).replace("\r", " ").replace("\n", " ").strip()
    if s.startswith(("=", "+", "-", "@", "\t")):
        return "'" + s
    return s


def _build_csv_filename(image_name: str) -> str:
    stem, _ = os.path.splitext(os.path.basename(image_name))
    safe_stem = re.sub(r'[\\/:*?"<>|]+', "_", stem).strip() or "eggplant"
    return f"{safe_stem}_解析結果.csv"


# ==========================================
# 2. 推論エンジンクラス (草勢管理用)
# ==========================================
class InferenceEngine:
    def __init__(self):
        self.depth_pipe = pipeline(
            "depth-estimation",
            model=AppConfig.DEPTH_MODEL_ID,
            device=AppConfig.DEVICE,
        )
        self.detector = None
        self.active_detector = False
        self.detector_error = ""
        try:
            model_path = _resolve_existing_path(AppConfig.YOLO_MODEL_PATH)
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"モデルファイルが見つかりません: {model_path}")
            file_size = os.path.getsize(model_path)
            if file_size == 0:
                raise ValueError(f"モデルファイルが空(0 bytes)です: {model_path}")
            with open(model_path, "rb") as f:
                head = f.read(64)
            if b"git-lfs" in head:
                raise ValueError(
                    f"モデルファイルが Git LFS ポインタのままです ({file_size} bytes)。"
                    "実体ファイルをアップロードしてください。"
                )
            self.detector = YOLO(model_path, task="detect")
            self.active_detector = True
        except Exception as e:
            self.detector_error = str(e)
            print(f"Detector Load Error: {e}")

    def get_depth(self, img_rgb: np.ndarray) -> np.ndarray:
        h, w = img_rgb.shape[:2]
        depth_out = self.depth_pipe(Image.fromarray(img_rgb))
        pred = depth_out["predicted_depth"]
        if isinstance(pred, torch.Tensor):
            raw = pred.squeeze().detach().cpu().numpy()
        else:
            raw = np.squeeze(np.array(pred))
        norm = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.resize(norm, (w, h), interpolation=cv2.INTER_LANCZOS4)

    def detect_objects(self, img_rgb: np.ndarray, roi: Tuple[int, int, int, int]) -> List[Dict]:
        if not self.active_detector or self.detector is None:
            return []
        ry1, ry2, rx1, rx2 = roi
        pil_img = Image.fromarray(img_rgb)

        results_raw = self.detector.predict(
            source=pil_img,
            conf=AppConfig.CONF_THRESHOLD,
            iou=AppConfig.NMS_THRESHOLD,
            device="cpu",
        )

        results = []
        for result in results_raw:
            for box in result.boxes:
                cls_id = int(box.cls)
                label = AppConfig.CLASSES[cls_id] if cls_id < len(AppConfig.CLASSES) else "eggplant"
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                bw, bh = x2 - x1, y2 - y1
                xc, yc = x1 + bw // 2, y1 + bh // 2
                if rx1 <= xc <= rx2 and ry1 <= yc <= ry2:
                    results.append({
                        "box": [x1, y1, bw, bh],
                        "class_id": cls_id if cls_id < len(AppConfig.CLASS_COLORS) else 0,
                        "label": label,
                    })
        return results


@st.cache_resource
def load_engine() -> InferenceEngine:
    return InferenceEngine()


# ==========================================
# 3. ユーティリティ & メインロジック
# ==========================================
class UIUtils:
    @staticmethod
    def fit_display_image(
        img: np.ndarray,
        target_w: int = AppConfig.RENDER_WIDTH,
        target_h: int = AppConfig.RENDER_HEIGHT,
    ) -> Tuple[np.ndarray, float, int, int]:
        """画像を一定サイズ(target_w x target_h)のキャンバスに収め、変換係数も返す"""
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
    def draw_roi_preview(img_rgb: np.ndarray, t: int, b: int, l: int, r: int) -> np.ndarray:
        h, w = img_rgb.shape[:2]
        y1, y2 = int(h * t / 100), int(h * b / 100)
        x1, x2 = int(w * l / 100), int(w * r / 100)
        preview = img_rgb.copy()
        if y1 < y2 and x1 < x2:
            dark = (preview * 0.45).astype(np.uint8)
            dark[y1:y2, x1:x2] = preview[y1:y2, x1:x2]
            preview = dark
        hi_canvas, scale, x_off, y_off = UIUtils.fit_display_image(preview)
        if y1 < y2 and x1 < x2:
            dx1, dy1 = int(x1 * scale) + x_off, int(y1 * scale) + y_off
            dx2, dy2 = int(x2 * scale) + x_off, int(y2 * scale) + y_off
            cv2.rectangle(hi_canvas, (dx1, dy1), (dx2, dy2), (0, 220, 0), 4)
        return hi_canvas

    @staticmethod
    def _get_size_style(length_cm: float) -> Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]:
        if length_cm <= 10.0:
            return "Small", AppConfig.COLORS["BOX_SMALL"], (0, 0, 0)
        elif length_cm <= 15.0:
            return "Medium", AppConfig.COLORS["BOX_MEDIUM"], (0, 0, 0)
        else:
            return "Large", AppConfig.COLORS["BOX_LARGE"], (255, 255, 255)

    @staticmethod
    def draw_detections_hires(
        canvas_bgr: np.ndarray,
        dets: List[Dict],
        pixel_per_cm: float,
        roi: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """高精細キャンバス(1280x960)に画像を配置してから枠・文字を描画する"""
        hi_bgr, scale, x_off, y_off = UIUtils.fit_display_image(canvas_bgr)

        ry1, ry2, rx1, rx2 = roi
        cv2.rectangle(
            hi_bgr,
            (int(rx1 * scale) + x_off, int(ry1 * scale) + y_off),
            (int(rx2 * scale) + x_off, int(ry2 * scale) + y_off),
            (255, 255, 255),
            3,
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.85
        text_thick = 2
        box_thick = 4
        fruit_idx = 1

        for d in dets:
            x, y, bw, bh = d["box"]
            if d["label"] == "eggplant":
                length_cm = max(bw, bh) / pixel_per_cm
                size_tag, color, text_color = UIUtils._get_size_style(length_cm)
                label_txt = f"{size_tag} #{fruit_idx} ({length_cm:.1f}cm)"
                fruit_idx += 1
            else:
                color = AppConfig.CLASS_COLORS[d["class_id"]]
                text_color = (0, 0, 0)
                label_txt = d["label"].upper()

            dx = int(x * scale) + x_off
            dy = int(y * scale) + y_off
            dbw = max(1, int(bw * scale))
            dbh = max(1, int(bh * scale))

            cv2.rectangle(hi_bgr, (dx, dy), (dx + dbw, dy + dbh), color, box_thick)

            (tw, th), baseline = cv2.getTextSize(label_txt, font, font_scale, text_thick)
            pad = 6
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

        return hi_bgr

    @staticmethod
    def create_radar_chart(leaf: float, flow: int, fruit: int) -> np.ndarray:
        labels = ["葉面積(%)", "花数(×10個)", "実数(×10個)"]
        data = [leaf, min(flow * 10, 100), min(fruit * 10, 100)]
        angles = np.linspace(0, 2 * np.pi, 3, endpoint=False).tolist()
        data += data[:1]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        v_set = AppConfig.OPTIMAL_RANGE
        o_min = v_set["min"] + [v_set["min"][0]]
        o_max = v_set["max"] + [v_set["max"][0]]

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

    @staticmethod
    def build_csv_bytes(
        field_name: str,
        image_name: str,
        t: int,
        b: int,
        l: int,
        r: int,
        dt: int,
        h1: int,
        h2: int,
        s1: int,
        s2: int,
        v1: int,
        v2: int,
        px_cm: float,
        leaf: float,
        flow: int,
        fruit: int,
        prev_csv_file,
    ) -> bytes:
        jst = timezone(timedelta(hours=+9))
        now = datetime.datetime.now(jst).strftime("%Y-%m-%d %H:%M:%S")
        new_row = pd.DataFrame({
            "日時": [now],
            "圃場名": [_sanitize_csv_text(field_name) or "未設定"],
            "画像名": [_sanitize_csv_text(os.path.basename(image_name))],
            "切り取り_上(%)": [t],
            "切り取り_下(%)": [b],
            "切り取り_左(%)": [l],
            "切り取り_右(%)": [r],
            "深度しきい値": [dt],
            "HSV_H_min": [h1],
            "HSV_H_max": [h2],
            "HSV_S_min": [s1],
            "HSV_S_max": [s2],
            "HSV_V_min": [v1],
            "HSV_V_max": [v2],
            "1cmあたりピクセル数": [px_cm],
            "葉面積(%)": [round(leaf, 2)],
            "花": [flow],
            "実": [fruit],
        })
        if prev_csv_file is not None:
            prev_csv_file.seek(0)
            df = pd.concat([pd.read_csv(prev_csv_file), new_row], ignore_index=True)
        else:
            df = new_row
        return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


def process_analysis(
    engine: InferenceEngine,
    img: np.ndarray,
    field_name: str,
    image_name: str,
    prev_csv_file,
    t: int,
    b: int,
    l: int,
    r: int,
    dt: int,
    h1: int,
    h2: int,
    s1: int,
    s2: int,
    v1: int,
    v2: int,
    px_cm: float,
):
    h, w = img.shape[:2]
    y1, y2 = int(h * t / 100), int(h * b / 100)
    x1, x2 = int(w * l / 100), int(w * r / 100)
    if y1 >= y2 or x1 >= x2:
        raise ValueError("切り取り範囲（上下・左右）を正しく設定してください。")

    roi = (y1, y2, x1, x2)
    depth = engine.get_depth(img)
    dets = engine.detect_objects(img, roi)

    canvas = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    c_depth, c_bgr = depth[y1:y2, x1:x2], canvas[y1:y2, x1:x2]
    mask_d = cv2.threshold(c_depth, 255 - dt, 255, cv2.THRESH_BINARY)[1]
    hsv = cv2.cvtColor(cv2.cvtColor(c_bgr, cv2.COLOR_BGR2RGB), cv2.COLOR_RGB2HSV)
    mask_c = cv2.inRange(hsv, np.array([h1, s1, v1]), np.array([h2, s2, v2]))
    leaf_mask = cv2.bitwise_and(mask_c, mask_d)

    blue_bg = np.full_like(c_bgr, AppConfig.COLORS["MASK_BLUE"])
    canvas[y1:y2, x1:x2] = np.where(
        leaf_mask[:, :, None] == 255,
        c_bgr,
        cv2.addWeighted(
            c_bgr,
            1 - AppConfig.COLORS["OVERLAY_ALPHA"],
            blue_bg,
            AppConfig.COLORS["OVERLAY_ALPHA"],
            0,
        ),
    )

    hi_bgr = UIUtils.draw_detections_hires(canvas, dets, px_cm, roi)

    leaf_pct = (cv2.countNonZero(leaf_mask) / leaf_mask.size) * 100
    flowers = sum(1 for d in dets if d["class_id"] == 1)
    fruits = sum(1 for d in dets if d["class_id"] == 0)

    res_img = cv2.cvtColor(hi_bgr, cv2.COLOR_BGR2RGB)
    res_chart = UIUtils.create_radar_chart(leaf_pct, flowers, fruits)

    v_set = AppConfig.OPTIMAL_RANGE
    leaf_min, leaf_max = v_set["min"][0], v_set["max"][0]
    flower_min, flower_max = v_set["min"][1] / 10, v_set["max"][1] / 10
    fruit_min, fruit_max = v_set["min"][2] / 10, v_set["max"][2] / 10

    if leaf_pct > leaf_max:
        leaf_msg = f"葉面積が大きすぎます。適正範囲まで{leaf_pct - leaf_max:.1f}％摘葉してください"
    elif leaf_pct < leaf_min:
        leaf_msg = "葉面積が小さいです。摘葉は控えてください。"
    else:
        leaf_msg = "葉面積は適正範囲内です。"

    if flowers > flower_max:
        flower_msg = f"花の数が多すぎます。適正範囲まで{int(flowers - flower_max)}個摘花してください"
    elif flowers < flower_min:
        flower_msg = "花の数が少ないです。"
    else:
        flower_msg = "花の数は適正範囲内です。"

    if fruits > fruit_max:
        fruit_msg = f"実の数が多すぎます。適正範囲まで{int(fruits - fruit_max)}個摘果してください"
    elif fruits < fruit_min:
        fruit_msg = "実の数が少ないです。"
    else:
        fruit_msg = "実の数は適正範囲内です。"

    display_field = field_name.strip() or "未設定"
    summary = (
        f"圃場名：{display_field}\n"
        f"葉面積率：{leaf_pct:.1f}％ 花の数：{flowers}個 実の数：{fruits}個\n"
        f"【コメント】\n"
        f"{leaf_msg}\n"
        f"{flower_msg}\n"
        f"{fruit_msg}"
    )
    if not engine.active_detector:
        summary += f"\n\n⚠️ 検出モデル未ロード: {engine.detector_error}"

    csv_bytes = UIUtils.build_csv_bytes(
        field_name,
        image_name,
        t,
        b,
        l,
        r,
        dt,
        h1,
        h2,
        s1,
        s2,
        v1,
        v2,
        px_cm,
        leaf_pct,
        flowers,
        fruits,
        prev_csv_file,
    )
    csv_filename = _build_csv_filename(image_name)
    return {
        "res_img": res_img,
        "res_chart": res_chart,
        "summary": summary,
        "csv_bytes": csv_bytes,
        "csv_filename": csv_filename,
    }


# ==========================================
# 4. UI構築（Streamlit）
# ==========================================
st.title("🍆 ナス栽培状況解析アプリデモ")

engine = load_engine()

col_in, col_out = st.columns([5, 6], gap="large")

with col_in:
    field_name = st.text_input("圃場名", value="", placeholder="例：第1ハウス")

    uploaded_img = st.file_uploader(
        "撮影画像をアップロード",
        type=["jpg", "jpeg", "png", "webp"],
    )

    resolved_samples = [_resolve_existing_path(p) for p in AppConfig.SAMPLE_IMAGES]
    existing_samples = [p for p in resolved_samples if os.path.exists(p)]
    selected_sample = None
    if existing_samples:
        sample_choice = st.selectbox(
            "またはサンプル画像を選択",
            ["（選択しない）"] + existing_samples,
        )
        if sample_choice != "（選択しない）":
            selected_sample = sample_choice

    img_source = None
    image_name = ""
    if uploaded_img is not None:
        img_source = np.array(Image.open(uploaded_img).convert("RGB"))
        image_name = uploaded_img.name
    elif selected_sample is not None:
        img_source = np.array(Image.open(selected_sample).convert("RGB"))
        image_name = os.path.basename(selected_sample)

    preview_slot = st.empty()

    s = AppConfig.DEFAULT_SETTINGS
    sl_t, sl_b = st.slider("上下切り取り範囲 (%)", 0, 100, (s["roi"][0], s["roi"][1]))
    sl_l, sl_r = st.slider("左右切り取り範囲 (%)", 0, 100, (s["roi"][2], s["roi"][3]))

    with st.expander("⚙ 詳細設定（深度・HSV・サイズ基準・過去CSV）", expanded=False):
        sl_dt = st.slider("深度しきい値", 0, 255, s["depth_thresh"])
        sl_h1 = st.slider("H min", 0, 179, s["hsv_min"][0])
        sl_h2 = st.slider("H max", 0, 179, s["hsv_max"][0])
        sl_s1 = st.slider("S min", 0, 255, s["hsv_min"][1])
        sl_s2 = st.slider("S max", 0, 255, s["hsv_max"][1])
        sl_v1 = st.slider("V min", 0, 255, s["hsv_min"][2])
        sl_v2 = st.slider("V max", 0, 255, s["hsv_max"][2])
        sl_px_cm = st.slider("1cmあたりのピクセル数", 5.0, 100.0, s["pixel_per_cm"], step=1.0)
        csv_in = st.file_uploader("過去の成長ログCSV読込（任意）", type=["csv"])

    if img_source is not None:
        if sl_t >= sl_b or sl_l >= sl_r:
            preview_slot.warning("切り取り範囲は上下・左右それぞれ幅を持たせて設定してください。")
        else:
            roi_preview = UIUtils.draw_roi_preview(img_source, sl_t, sl_b, sl_l, sl_r)
            preview_slot.image(
                roi_preview,
                caption="入力画像プレビュー（緑枠が解析範囲）",
                use_container_width=True,
            )

    run_btn = st.button("🚀 解析実行", type="primary", use_container_width=True)

with col_out:
    if run_btn:
        if img_source is None:
            st.warning("画像を選択またはアップロードしてください。")
        else:
            with st.spinner("解析を実行中..."):
                try:
                    st.session_state["anal_result"] = process_analysis(
                        engine,
                        img_source,
                        field_name,
                        image_name,
                        csv_in,
                        sl_t,
                        sl_b,
                        sl_l,
                        sl_r,
                        sl_dt,
                        sl_h1,
                        sl_h2,
                        sl_s1,
                        sl_s2,
                        sl_v1,
                        sl_v2,
                        sl_px_cm,
                    )
                except Exception as e:
                    st.error(f"解析中にエラーが発生しました: {e}")

    cached_res = st.session_state.get("anal_result")
    if isinstance(cached_res, dict):
        st.image(
            cached_res["res_img"],
            caption="解析結果（緑:10cm以下 / 黄:10〜15cm / 赤:15cm超）",
            use_container_width=True,
        )
        st.image(cached_res["res_chart"], caption="ステータス", use_container_width=True)
        st.text_area("サマリー", value=cached_res["summary"], height=150)
        st.download_button(
            label="📥 成長ログCSVダウンロード",
            data=cached_res["csv_bytes"],
            file_name=cached_res["csv_filename"],
            mime="text/csv",
        )
    else:
        if "anal_result" in st.session_state:
            del st.session_state["anal_result"]
        st.info("左側で画像を選択し、切り取り範囲を設定して「🚀 解析実行」を押してください。")
