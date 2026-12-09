import os
import io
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
    page_title="ナス草勢解析システム",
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

    COLORS = {
        "MASK_BLUE": (255, 100, 0),
        "BOX_FRUIT": (0, 0, 255),
        "BOX_FLOWER": (0, 255, 255),
        "TEXT_WHITE": (0, 0, 0),
        "OVERLAY_ALPHA": 0.5,
    }
    CLASSES = ["eggplant", "flower"]
    CLASS_COLORS = [COLORS["BOX_FRUIT"], COLORS["BOX_FLOWER"]]

    VARIETY_SETTINGS = {
        "筑陽（ハウス栽培）": {"min": [20, 10, 20], "max": [95, 90, 60]},
        "筑陽（露地栽培）": {"min": [10, 5, 10], "max": [90, 80, 50]},
    }

    CSV_PLOT_CONFIG = {
        "flower": {"col": "花", "label": "花の数 (個)", "min": 3, "max": 6, "ymin": 0, "ymax": 10},
        "fruit": {"col": "実", "label": "実の数 (個)", "min": 2, "max": 8, "ymin": 0, "ymax": 10},
        "leaf": {"col": "葉面積(%)", "label": "葉面積率 (%)", "min": 30, "max": 70, "ymin": 0, "ymax": 100},
    }

    DEFAULT_SETTINGS = {
        "roi": [10, 90, 10, 90],
        "depth_thresh": 200,
        "hsv_min": [30, 10, 0],
        "hsv_max": [90, 255, 255],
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
    def draw_box(canvas, label, box, color):
        x, y, w, h = box
        thickness = max(2, int(canvas.shape[0] / 600))
        font_scale = max(0.7, canvas.shape[0] / 1200)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness * 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        text_y = max(th + 10, y)
        cv2.rectangle(canvas, (x, text_y - th - 10), (x + tw, text_y), color, -1)
        cv2.putText(canvas, label, (x, text_y - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

    @staticmethod
    def create_radar_chart(leaf: float, flow: int, fruit: int, variety: str) -> np.ndarray:
        labels = ["葉面積(%)", "花数(×10個)", "実数(×10個)"]
        data = [leaf, min(flow * 10, 100), min(fruit * 10, 100)]
        angles = np.linspace(0, 2 * np.pi, 3, endpoint=False).tolist()
        data += data[:1]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        v_set = AppConfig.VARIETY_SETTINGS.get(variety, {"min": [0, 0, 0], "max": [100, 100, 100]})
        o_min = v_set["min"] + [v_set["min"][0]]
        o_max = v_set["max"] + [v_set["max"][0]]

        ax.fill(angles, o_max, color="lightgreen", alpha=0.3, label="適正範囲")
        ax.fill(angles, o_min, color="white", alpha=1.0)
        ax.plot(angles, data, color="darkgreen", linewidth=3, marker="o", markersize=8, label="現在の状態")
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
    def build_csv_bytes(variety: str, leaf: float, flow: int, fruit: int, prev_csv_file) -> bytes:
        jst = timezone(timedelta(hours=+9))
        now = datetime.datetime.now(jst).strftime("%Y-%m-%d %H:%M:%S")
        new_row = pd.DataFrame({
            "日時": [now],
            "品種": [variety],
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
    variety: str,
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
):
    h, w = img.shape[:2]
    y1, y2 = int(h * t / 100), int(h * b / 100)
    x1, x2 = int(w * l / 100), int(w * r / 100)
    if y1 >= y2 or x1 >= x2:
        raise ValueError("切り取り範囲（上下・左右）の最小値が最大値以上になっています。")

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
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 2)
    for d in dets:
        UIUtils.draw_box(canvas, d["label"].upper(), d["box"], AppConfig.CLASS_COLORS[d["class_id"]])

    leaf_pct = (cv2.countNonZero(leaf_mask) / leaf_mask.size) * 100
    flowers = sum(1 for d in dets if d["class_id"] == 1)
    fruits = sum(1 for d in dets if d["class_id"] == 0)

    res_img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    res_chart = UIUtils.create_radar_chart(leaf_pct, flowers, fruits, variety)

    v_set = AppConfig.VARIETY_SETTINGS.get(variety, {"min": [0, 0, 0], "max": [100, 100, 100]})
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

    summary = (
        f"葉面積率：{leaf_pct:.1f}％ 花の数：{flowers}個 実の数：{fruits}個\n"
        f"【コメント】\n"
        f"{leaf_msg}\n"
        f"{flower_msg}\n"
        f"{fruit_msg}"
    )
    if not engine.active_detector:
        summary += f"\n\n⚠️ 検出モデル未ロード: {engine.detector_error}"

    csv_bytes = UIUtils.build_csv_bytes(variety, leaf_pct, flowers, fruits, prev_csv_file)
    return res_img, res_chart, summary, csv_bytes


def create_sample_df(no: int) -> pd.DataFrame:
    dates = pd.date_range(start="2026-05-01", periods=10, freq="D")
    return pd.DataFrame({
        "日時": dates.strftime("%Y-%m-%d %H:%M:%S"),
        "品種": [f"サンプル{no}"] * 10,
        "葉面積(%)": np.clip(np.random.normal(50 if no == 1 else 30, 5, 10), 0, 100),
        "花": np.random.randint(2, 8, 10),
        "実": np.random.randint(1, 5, 10),
    })


def render_csv_plots(dfs: List[pd.DataFrame]):
    for _, cfg in AppConfig.CSV_PLOT_CONFIG.items():
        fig, ax = plt.subplots(figsize=(17, 11))
        ax.axhspan(cfg["min"], cfg["max"], color="green", alpha=0.1, label="適正範囲")
        for i, df in enumerate(dfs):
            df = df.copy()
            df["日時"] = pd.to_datetime(df["日時"])
            df = df.sort_values("日時")
            ax.plot(
                df["日時"],
                df[cfg["col"]],
                marker="o",
                linewidth=8,
                markersize=16,
                label=f"データ {i + 1}",
            )
        ax.set_ylim(cfg["ymin"], cfg["ymax"])
        ax.set_title(f"{cfg['label']} の推移", fontsize=39, fontweight="bold", pad=20)
        ax.set_ylabel(cfg["label"], fontsize=32)
        ax.set_xlabel("日時", fontsize=32)
        ax.tick_params(axis="both", labelsize=29)
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=30, loc="upper right", frameon=True, shadow=True)
        ax.grid(True, linestyle="--", alpha=0.7)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ==========================================
# 4. UI構築（Streamlit）
# ==========================================
st.title("🍆 ナス栽培状況 総合解析システム")

engine = load_engine()

tab_anal, tab_csv = st.tabs(["🍆 草勢解析", "📊 CSVデータ解析"])

# --- タブ1: 草勢解析（初期表示） ---
with tab_anal:
    col_in, col_out = st.columns([2, 3])

    with col_in:
        variety = st.selectbox("品種・栽培方式", list(AppConfig.VARIETY_SETTINGS.keys()))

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

        with st.expander("🌱 草勢解析パラメータ設定", expanded=False):
            s = AppConfig.DEFAULT_SETTINGS
            sl_t = st.slider("上切り取り範囲%", 0, 100, s["roi"][0])
            sl_b = st.slider("下切り取り範囲%", 0, 100, s["roi"][1])
            sl_l = st.slider("左切り取り範囲%", 0, 100, s["roi"][2])
            sl_r = st.slider("右切り取り範囲%", 0, 100, s["roi"][3])
            sl_dt = st.slider("深度しきい値", 0, 255, s["depth_thresh"])
            sl_h1 = st.slider("H min", 0, 179, s["hsv_min"][0])
            sl_h2 = st.slider("H max", 0, 179, s["hsv_max"][0])
            sl_s1 = st.slider("S min", 0, 255, s["hsv_min"][1])
            sl_s2 = st.slider("S max", 0, 255, s["hsv_max"][1])
            sl_v1 = st.slider("V min", 0, 255, s["hsv_min"][2])
            sl_v2 = st.slider("V max", 0, 255, s["hsv_max"][2])
            csv_in = st.file_uploader("過去の成長ログCSV読込（任意）", type=["csv"])

        run_btn = st.button("🚀 解析実行", type="primary", use_container_width=True)

    with col_out:
        img_source = None
        if uploaded_img is not None:
            img_source = np.array(Image.open(uploaded_img).convert("RGB"))
        elif selected_sample is not None:
            img_source = np.array(Image.open(selected_sample).convert("RGB"))

        if run_btn:
            if img_source is None:
                st.warning("画像を選択またはアップロードしてください。")
            else:
                with st.spinner("解析を実行中..."):
                    try:
                        res_img, res_chart, summary, csv_bytes = process_analysis(
                            engine,
                            img_source,
                            variety,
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
                        )
                        st.session_state["anal_result"] = (res_img, res_chart, summary, csv_bytes)
                    except Exception as e:
                        st.error(f"解析中にエラーが発生しました: {e}")

        if "anal_result" in st.session_state:
            res_img, res_chart, summary, csv_bytes = st.session_state["anal_result"]
            st.image(res_img, caption="解析結果", use_container_width=True)
            st.image(res_chart, caption="ステータス", use_container_width=True)
            st.text_area("サマリー", value=summary, height=150)
            st.download_button(
                label="📥 成長ログCSVダウンロード",
                data=csv_bytes,
                file_name="eggplant_growth_log.csv",
                mime="text/csv",
            )
        elif img_source is not None:
            st.image(img_source, caption="入力画像プレビュー", use_container_width=True)


# --- タブ2: 時系列データ解析 ---
with tab_csv:
    st.subheader("📊 時系列データ解析")

    c1, c2 = st.columns(2)
    with c1:
        csv_f1 = st.file_uploader("分析データ1", type=["csv"], key="csv_f1")
        if st.button("📋 サンプル1読込", key="btn_s1"):
            st.session_state["sample_df1"] = create_sample_df(1)
    with c2:
        csv_f2 = st.file_uploader("比較用データ（任意）", type=["csv"], key="csv_f2")
        if st.button("📋 サンプル2読込", key="btn_s2"):
            st.session_state["sample_df2"] = create_sample_df(2)

    dfs_to_plot: List[pd.DataFrame] = []
    if csv_f1 is not None:
        csv_f1.seek(0)
        dfs_to_plot.append(pd.read_csv(csv_f1))
    elif "sample_df1" in st.session_state:
        dfs_to_plot.append(st.session_state["sample_df1"])

    if csv_f2 is not None:
        csv_f2.seek(0)
        dfs_to_plot.append(pd.read_csv(csv_f2))
    elif "sample_df2" in st.session_state:
        dfs_to_plot.append(st.session_state["sample_df2"])

    if st.button("📈 グラフを更新", type="primary", use_container_width=True):
        if not dfs_to_plot:
            st.warning("CSVファイルをアップロードするか、サンプルを読み込んでください。")
        else:
            render_csv_plots(dfs_to_plot)
