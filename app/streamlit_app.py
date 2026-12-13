"""SteelSight — Industrial Surface Defect Inspection Console.

Designed for Bharat Steel Rolling Mills, Pune.
Connects to the FastAPI backend at STEELSIGHT_API_URL (default: http://localhost:8000).
"""

from __future__ import annotations

import base64
import json
import os
from io import BytesIO
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
from PIL import Image

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
API_URL = os.getenv("STEELSIGHT_API_URL", "http://localhost:8000").rstrip("/")
TEST_MANIFEST = PROJECT_ROOT / "data" / "processed" / "test.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"

DISPLAY_NAMES = {
    "crazing": "Crazing",
    "inclusion": "Inclusion",
    "patches": "Patches",
    "pitted_surface": "Pitted Surface",
    "rolled-in_scale": "Rolled-in Scale",
    "scratches": "Scratches",
}

LOGO_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 210 44" width="196" height="41" fill="none" role="img" aria-label="SteelSight">
  <g transform="translate(0, 4)">
    <rect x="0" y="0" width="36" height="36" rx="7" fill="#161B22" stroke="#2A3340" stroke-width="1.5"/>
    <path d="M8 10H22L28 16H14L8 10Z" fill="#EDF1F5"/>
    <path d="M28 26H14L8 20H22L28 26Z" fill="#94A3B8"/>
    <rect x="5" y="17.1" width="26" height="1.8" rx="0.9" fill="#E07A22"/>
    <circle cx="29" cy="18" r="2.2" fill="#F28C33"/>
  </g>
  <text x="48" y="25" fill="#EDF1F5" font-family="'Space Grotesk', system-ui, sans-serif" font-size="21" font-weight="700" letter-spacing="-0.025em">Steel<tspan fill="#E07A22">Sight</tspan></text>
  <text x="49" y="36.5" fill="#94A3B8" font-family="'IBM Plex Mono', monospace" font-size="8.5" letter-spacing="0.09em">SURFACE QA · PUNE</text>
</svg>
"""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --bg: #0E1116;
  --surface: #161B22;
  --elevated: #1E2530;
  --border: #2A3340;
  --text: #EDF1F5;
  --muted: #94A3B8;
  --amber: #E07A22;
  --amber-hover: #F28C33;
  --ok: #2F9E66;
  --warn: #E0A82E;
  --err: #DC4C46;
}

html, body, [class*="css"] {
  font-family: 'IBM Plex Sans', system-ui, sans-serif;
  color: var(--text);
}

.stApp {
  background-color: var(--bg);
}

/* Remove default Streamlit header & footer chrome */
#MainMenu, footer, header[data-testid="stHeader"] {
  visibility: hidden;
  height: 0;
}

.block-container {
  max-width: 1280px;
  padding-top: 1.25rem;
  padding-bottom: 2.5rem;
}

/* Brand Header Bar */
.ss-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.75rem 0 1rem 0;
  border-bottom: 1px solid var(--border);
  margin-bottom: 1.25rem;
}

.ss-meta {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.78rem;
  color: var(--muted);
}

.ss-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.28rem 0.65rem;
  border-radius: 999px;
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--text);
  font-size: 0.74rem;
}

.ss-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}
.ss-dot-ok { background: var(--ok); }
.ss-dot-off { background: var(--err); }

/* Clean Horizontal Tabs */
div[data-testid="stTabs"] [role="tablist"] {
  gap: 1.5rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 1.25rem;
}
div[data-testid="stTabs"] button[role="tab"] {
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 600;
  font-size: 0.92rem;
  color: var(--muted);
  padding: 0.5rem 0 0.65rem 0;
  background: transparent;
  border: none;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
  color: var(--text);
  border-bottom: 2px solid var(--amber);
}

/* Panels & Readouts */
.ss-panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1rem 1.15rem;
}

.ss-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.85rem;
  margin-bottom: 1.25rem;
}

@media (max-width: 768px) {
  .ss-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.ss-kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.9rem 1rem;
}

.ss-kpi-label {
  font-size: 0.78rem;
  color: var(--muted);
  margin-bottom: 0.35rem;
}

.ss-kpi-value {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 1.55rem;
  font-weight: 600;
  color: var(--text);
  font-variant-numeric: tabular-nums;
}

.ss-verdict {
  display: inline-block;
  padding: 0.25rem 0.65rem;
  border-radius: 4px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.04em;
}
.ss-verdict-defective {
  background: rgba(220, 76, 70, 0.14);
  color: #F48C88;
  border: 1px solid rgba(220, 76, 70, 0.45);
}
.ss-verdict-review {
  background: rgba(224, 168, 46, 0.14);
  color: #F2C96B;
  border: 1px solid rgba(224, 168, 46, 0.45);
}
.ss-verdict-ok {
  background: rgba(47, 158, 102, 0.14);
  color: #6FD19D;
  border: 1px solid rgba(47, 158, 102, 0.45);
}

.ss-section-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.05rem;
  font-weight: 600;
  color: var(--text);
  margin: 0 0 0.6rem 0;
}

.ss-mono {
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
}

/* Primary action button */
div.stButton > button[kind="primary"] {
  background-color: var(--amber);
  color: #0E1116;
  border: none;
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 600;
  border-radius: 6px;
}
div.stButton > button[kind="primary"]:hover {
  background-color: var(--amber-hover);
  color: #0E1116;
}
</style>
"""


def _fetch_health() -> dict | None:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=2.5)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def _verdict_badge(status: str) -> str:
    cls = {
        "DEFECTIVE": "ss-verdict-defective",
        "MANUAL_REVIEW": "ss-verdict-review",
        "OK": "ss-verdict-ok",
    }.get(status, "ss-verdict-review")
    return f'<span class="ss-verdict {cls}">{status.replace("_", " ")}</span>'


def _load_sample_paths() -> dict[str, Path]:
    if not TEST_MANIFEST.exists():
        return {}
    df = pd.read_csv(TEST_MANIFEST)
    samples: dict[str, Path] = {}
    for cls, group in df.groupby("label"):
        p = Path(group.iloc[0]["image_path"])
        if p.exists():
            samples[DISPLAY_NAMES.get(cls, cls)] = p
    return samples


def _render_header(health: dict | None) -> None:
    if health and health.get("model_loaded"):
        dot_cls = "ss-dot-ok"
        label = f"{health['device'].upper()} · {health['model_version']}"
        status_text = "Model ready"
    else:
        dot_cls = "ss-dot-off"
        label = "API offline"
        status_text = "Start FastAPI server"

    st.markdown(
        f"""
        <div class="ss-header">
          <div>{LOGO_SVG}</div>
          <div class="ss-meta">
            <span>Bharat Steel Rolling Mills</span>
            <span class="ss-pill"><span class="ss-dot {dot_cls}"></span>{status_text}</span>
            <span class="ss-pill">{label}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _tab_inspect(health: dict | None) -> None:
    left, right = st.columns([0.42, 0.58], gap="large")

    with left:
        st.markdown('<p class="ss-section-title">Input strip</p>', unsafe_allow_html=True)
        shift = st.selectbox("Production shift", ["A", "B", "C"], index=0, key="single_shift")
        uploaded = st.file_uploader(
            "Upload steel surface image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            key="single_upload",
        )

        samples = _load_sample_paths()
        chosen_sample: Path | None = None
        if samples:
            sample_label = st.selectbox(
                "Or pick a held-out NEU test strip",
                ["— None —"] + list(samples.keys()),
                index=0,
            )
            if sample_label != "— None —":
                chosen_sample = samples[sample_label]

        image_bytes: bytes | None = None
        filename = "strip.png"
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            filename = uploaded.name
        elif chosen_sample is not None:
            image_bytes = chosen_sample.read_bytes()
            filename = chosen_sample.name

        if image_bytes is not None:
            preview = Image.open(BytesIO(image_bytes)).convert("L")
            st.image(preview, use_container_width=True)

        run_btn = st.button(
            "Run inspection",
            type="primary",
            use_container_width=True,
            disabled=(image_bytes is None or health is None),
        )

    with right:
        st.markdown('<p class="ss-section-title">Inspection readout</p>', unsafe_allow_html=True)
        if health is None:
            st.warning(
                f"Cannot reach SteelSight API at `{API_URL}`. "
                "Start it with `uvicorn api.main:app --port 8000`."
            )
            return

        if run_btn and image_bytes is not None:
            with st.spinner("Running ResNet18 + Grad-CAM + PatchCore..."):
                resp = requests.post(
                    f"{API_URL}/predict",
                    files={"file": (filename, image_bytes, "application/octet-stream")},
                    data={"shift": shift, "include_heatmap": "true"},
                    timeout=30,
                )
            if resp.ok:
                st.session_state["last_prediction"] = resp.json()
                st.session_state["last_original"] = image_bytes
            else:
                st.error(f"Inspection failed: {resp.text}")

        pred = st.session_state.get("last_prediction")
        if not pred:
            st.markdown(
                """
                <div class="ss-panel" style="color:#94A3B8; font-size:0.9rem;">
                  Upload a hot-rolled steel strip image or pick a NEU test strip on the left,
                  then click <strong style="color:#EDF1F5;">Run inspection</strong> to view the
                  classification verdict, confidence score, anomaly score, and Grad-CAM overlay.
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        display_cls = DISPLAY_NAMES.get(pred["predicted_class"], pred["predicted_class"])
        anomaly_str = f'{pred["anomaly_score"]:.3f}' if pred.get("anomaly_score") is not None else "n/a"
        thr_str = f'{pred["anomaly_threshold"]:.3f}' if pred.get("anomaly_threshold") is not None else "n/a"

        st.markdown(
            f"""
            <div class="ss-panel" style="margin-bottom:1rem;">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.85rem;">
                <div>
                  <div style="font-size:0.78rem; color:#94A3B8;">Detected defect</div>
                  <div style="font-family:'Space Grotesk',sans-serif; font-size:1.55rem; font-weight:700; color:#EDF1F5;">{display_cls}</div>
                </div>
                {_verdict_badge(pred["status"])}
              </div>
              <div style="display:grid; grid-template-columns:repeat(3,1fr); gap:0.75rem; border-top:1px solid #2A3340; padding-top:0.75rem;">
                <div>
                  <div style="font-size:0.74rem; color:#94A3B8;">Confidence</div>
                  <div class="ss-mono" style="font-size:1.15rem; font-weight:600;">{pred["confidence"]*100:.1f}%</div>
                </div>
                <div>
                  <div style="font-size:0.74rem; color:#94A3B8;">Anomaly score (thr {thr_str})</div>
                  <div class="ss-mono" style="font-size:1.15rem; font-weight:600;">{anomaly_str}</div>
                </div>
                <div>
                  <div style="font-size:0.74rem; color:#94A3B8;">Latency</div>
                  <div class="ss-mono" style="font-size:1.15rem; font-weight:600;">{pred["latency_ms"]:.1f} ms</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Side-by-side Original vs Grad-CAM Overlay
        orig_bytes = st.session_state.get("last_original")
        heatmap_b64 = pred.get("heatmap_b64")
        if orig_bytes and heatmap_b64:
            c1, c2 = st.columns(2)
            with c1:
                st.caption("Original grayscale")
                st.image(Image.open(BytesIO(orig_bytes)).convert("L"), use_container_width=True)
            with c2:
                st.caption("Grad-CAM defect localization")
                st.image(base64.b64decode(heatmap_b64), use_container_width=True)

        # Inline Manual Review override form
        with st.expander("Log manual review correction"):
            with st.form(key=f"review_form_{pred['id']}"):
                reviewer = st.text_input("Reviewer name", value="Shift Supervisor")
                corrected = st.selectbox(
                    "Verified class",
                    list(DISPLAY_NAMES.keys()),
                    index=list(DISPLAY_NAMES.keys()).index(pred["predicted_class"])
                    if pred["predicted_class"] in DISPLAY_NAMES
                    else 0,
                )
                note = st.text_input("Note", placeholder="Optional observation")
                submitted = st.form_submit_button("Save review")
                if submitted:
                    r = requests.post(
                        f"{API_URL}/inspections/{pred['id']}/review",
                        json={"reviewer": reviewer, "corrected_class": corrected, "note": note},
                        timeout=10,
                    )
                    if r.ok:
                        st.success(f"Review saved for inspection #{pred['id']}.")
                    else:
                        st.error(r.text)


def _tab_batch(health: dict | None) -> None:
    st.markdown('<p class="ss-section-title">Batch strip inspection</p>', unsafe_allow_html=True)
    col_a, col_b = st.columns([0.75, 0.25])
    with col_a:
        uploads = st.file_uploader(
            "Upload multiple steel strip images",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
            key="batch_upload",
        )
    with col_b:
        shift = st.selectbox("Shift", ["A", "B", "C"], index=0, key="batch_shift")

    if st.button(
        "Scan batch",
        type="primary",
        disabled=(not uploads or health is None),
    ):
        files_payload = [
            ("files", (f.name, f.getvalue(), "application/octet-stream")) for f in uploads
        ]
        with st.spinner(f"Scanning {len(uploads)} images..."):
            resp = requests.post(
                f"{API_URL}/predict/batch",
                files=files_payload,
                data={"shift": shift, "include_heatmap": "false"},
                timeout=120,
            )
        if resp.ok:
            st.session_state["last_batch"] = resp.json()
        else:
            st.error(resp.text)

    batch = st.session_state.get("last_batch")
    if not batch:
        return

    st.markdown(
        f"""
        <div class="ss-kpi-grid">
          <div class="ss-kpi"><div class="ss-kpi-label">Total scanned</div><div class="ss-kpi-value">{batch['total']}</div></div>
          <div class="ss-kpi"><div class="ss-kpi-label">Defective</div><div class="ss-kpi-value">{batch['defective_count']}</div></div>
          <div class="ss-kpi"><div class="ss-kpi-label">Manual review</div><div class="ss-kpi-value">{batch['manual_review_count']}</div></div>
          <div class="ss-kpi"><div class="ss-kpi-label">Batch shift</div><div class="ss-kpi-value">{shift}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = pd.DataFrame(batch["results"])[
        ["id", "filename", "predicted_class", "confidence", "anomaly_score", "status", "latency_ms", "model_version"]
    ]
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "Export batch CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="steelsight_batch_results.csv",
        mime="text/csv",
    )


def _dark_fig(figsize=(5.5, 3.2)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#161B22")
    ax.set_facecolor("#161B22")
    ax.tick_params(colors="#94A3B8", labelsize=8.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#2A3340")
    return fig, ax


def _tab_analytics(health: dict | None) -> None:
    if health is None:
        st.warning("API offline — start FastAPI to load inspection logs and analytics.")
        return

    try:
        stats = requests.get(f"{API_URL}/stats", timeout=5).json()
        hist = requests.get(f"{API_URL}/history?limit=200", timeout=5).json()
    except requests.RequestException as exc:
        st.error(f"Failed to load stats: {exc}")
        return

    total = stats["total_inspections"]
    def_rate = (stats["defective_count"] / total * 100.0) if total else 0.0

    st.markdown(
        f"""
        <div class="ss-kpi-grid">
          <div class="ss-kpi"><div class="ss-kpi-label">Total inspections</div><div class="ss-kpi-value">{total}</div></div>
          <div class="ss-kpi"><div class="ss-kpi-label">Defective rate</div><div class="ss-kpi-value">{def_rate:.1f}%</div></div>
          <div class="ss-kpi"><div class="ss-kpi-label">Manual review rate</div><div class="ss-kpi-value">{stats['manual_review_rate_pct']:.1f}%</div></div>
          <div class="ss-kpi"><div class="ss-kpi-label">Mean latency</div><div class="ss-kpi-value">{stats['avg_latency_ms']:.0f} ms</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if total == 0:
        st.info("No inspections logged yet. Run a single or batch scan to populate the dashboard.")
        return

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<p class="ss-section-title">Daily defect rate (%)</p>', unsafe_allow_html=True)
        daily = stats.get("daily", [])
        if daily:
            fig, ax = _dark_fig()
            dates = [d["date"] for d in daily]
            rates = [d["defect_rate_pct"] for d in daily]
            ax.bar(dates, rates, color="#E07A22", width=0.55)
            ax.set_ylabel("Defective %", color="#94A3B8", fontsize=8.5)
            ax.set_ylim(0, 105)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with c2:
        st.markdown('<p class="ss-section-title">Defects by class</p>', unsafe_allow_html=True)
        by_cls = stats.get("by_class", [])
        if by_cls:
            fig, ax = _dark_fig()
            labels = [DISPLAY_NAMES.get(x["defect_class"], x["defect_class"]) for x in by_cls]
            vals = [x["count"] for x in by_cls]
            ax.barh(labels[::-1], vals[::-1], color="#4E6B8A", height=0.6)
            ax.set_xlabel("Count", color="#94A3B8", fontsize=8.5)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.markdown('<p class="ss-section-title" style="margin-top:1.25rem;">Inspection log</p>', unsafe_allow_html=True)
    df = pd.DataFrame(hist)
    keep = ["id", "created_at", "shift", "filename", "predicted_class", "confidence", "anomaly_score", "status", "latency_ms", "model_version"]
    st.dataframe(df[[c for c in keep if c in df.columns]], use_container_width=True, hide_index=True)

    st.download_button(
        "Export full log CSV",
        data=requests.get(f"{API_URL}/export/csv", timeout=10).content,
        file_name="steelsight_inspections.csv",
        mime="text/csv",
    )


def _tab_system() -> None:
    st.markdown('<p class="ss-section-title">Verified benchmark comparison (NEU-DET test set, n=270)</p>', unsafe_allow_html=True)
    rows = []
    for name in ("hog_svm", "resnet18"):
        p = REPORTS_DIR / f"eval_{name}.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            rows.append(
                {
                    "Model": name.upper().replace("_", "+"),
                    "Version": data["model_version"],
                    "Accuracy": f"{data['accuracy']*100:.2f}%",
                    "Macro Recall": f"{data['macro_recall']*100:.2f}%",
                    "Macro F1": f"{data['macro_f1']*100:.2f}%",
                    "Mean Latency": f"{data['latency_ms']['mean']:.2f} ms",
                    "P95 Latency": f"{data['latency_ms']['p95']:.2f} ms",
                }
            )
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No evaluation reports found yet in `reports/`.")

    pc_path = REPORTS_DIR / "train_patchcore_summary.json"
    if pc_path.exists():
        pc = json.loads(pc_path.read_text(encoding="utf-8"))
        st.markdown('<p class="ss-section-title" style="margin-top:1.25rem;">PatchCore anomaly memory bank</p>', unsafe_allow_html=True)
        st.json(pc)
        if pc.get("is_synthetic_reference"):
            st.warning(
                "Demo reference bank active (synthetic clean brushed-steel texture). "
                "Before plant deployment, refit with real defect-free hot-rolled steel images using "
                "`python -m src.models.anomaly --normal-dir /path/to/ok_images`."
            )


def main() -> None:
    st.set_page_config(
        page_title="SteelSight · Surface Defect QA",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    health = _fetch_health()
    _render_header(health)

    tabs = st.tabs(["Inspect Strip", "Batch Scan", "Analytics & Log", "System Status"])
    with tabs[0]:
        _tab_inspect(health)
    with tabs[1]:
        _tab_batch(health)
    with tabs[2]:
        _tab_analytics(health)
    with tabs[3]:
        _tab_system()


if __name__ == "__main__":
    main()
