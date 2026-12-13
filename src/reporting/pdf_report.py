"""Official PDF certificate & lot report generators for SteelSight.

Produces two distinct, executive-grade PDF documents:
1. generate_single_certificate_pdf() — 1-page Official Single Strip Inspection Certificate
   (SteelSight vector logo, side-by-side original + Grad-CAM overlay, confidence & anomaly
   gauges, traceability details, review note, QA sign-off stamp).
2. generate_batch_lot_report_pdf() — 3-page Official Batch / Lot Quality Dossier
   (SteelSight vector logo, industrial hero banner, KPI cards, defect & confidence charts,
   full traceable log, Grad-CAM visual evidence gallery, verified benchmarks, roadmap & sign-off).
"""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from reportlab.graphics.shapes import Circle, Drawing, Path as RLPath, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import CLASS_DISPLAY_NAMES, DEFAULT_MODEL_VERSION, PROJECT_ROOT, REPORTS_DIR

matplotlib.use("Agg")

# SteelSight Official Industrial Palette
INK = colors.HexColor("#0B0E13")
SLATE = colors.HexColor("#161B22")
STEEL_MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#CBD5E1")
PANEL = colors.HexColor("#F8FAFC")
PANEL_ALT = colors.HexColor("#F1F5F9")
AMBER = colors.HexColor("#E07A22")
AMBER_LIGHT = colors.HexColor("#FEF3E7")
TEXT_MAIN = colors.HexColor("#0F172A")
STATUS_RED = colors.HexColor("#B91C1C")
STATUS_RED_BG = colors.HexColor("#FEE2E2")
STATUS_AMBER = colors.HexColor("#B45309")
STATUS_AMBER_BG = colors.HexColor("#FEF3C7")
STATUS_GREEN = colors.HexColor("#15803D")
STATUS_GREEN_BG = colors.HexColor("#DCFCE7")


def _steelsight_logo_drawing(scale: float = 1.0) -> Drawing:
    """Crisp vector SteelSight logo mark + wordmark matching app/assets/steelsight_logo.svg."""
    d = Drawing(165 * scale, 36 * scale)
    s = scale

    # Rounded icon box
    d.add(Rect(0, 2 * s, 32 * s, 32 * s, rx=6 * s, ry=6 * s, fillColor=SLATE, strokeColor=colors.HexColor("#2A3340"), strokeWidth=1.0))

    # Top rolled steel plate
    top = RLPath(fillColor=colors.HexColor("#F0F4F8"), strokeColor=None)
    top.moveTo(6.5 * s, 26 * s)
    top.lineTo(19.5 * s, 26 * s)
    top.lineTo(25 * s, 21 * s)
    top.lineTo(12 * s, 21 * s)
    top.closePath()
    d.add(top)

    # Bottom rolled steel plate
    bot = RLPath(fillColor=colors.HexColor("#94A3B8"), strokeColor=None)
    bot.moveTo(25.5 * s, 10 * s)
    bot.lineTo(12.5 * s, 10 * s)
    bot.lineTo(7 * s, 15 * s)
    bot.lineTo(20 * s, 15 * s)
    bot.closePath()
    d.add(bot)

    # Molten amber optical laser line
    d.add(Rect(4.5 * s, 17.2 * s, 23 * s, 1.7 * s, rx=0.8 * s, ry=0.8 * s, fillColor=AMBER, strokeColor=None))
    d.add(Circle(26 * s, 18 * s, 2.0 * s, fillColor=colors.HexColor("#F28C33"), strokeColor=None))

    # Wordmark
    d.add(String(40 * s, 16 * s, "Steel", fontName="Helvetica-Bold", fontSize=17 * s, fillColor=colors.white))
    d.add(String(81.5 * s, 16 * s, "Sight", fontName="Helvetica-Bold", fontSize=17 * s, fillColor=AMBER))
    d.add(String(40.5 * s, 7 * s, "BHARAT STEEL · PUNE", fontName="Helvetica", fontSize=6.8 * s, fillColor=colors.HexColor("#94A3B8")))
    return d


def _draw_official_chrome(canvas, doc, doc_label: str, ref_id: str, model_version: str) -> None:
    w, h = A4
    canvas.saveState()
    # Top molten-amber hairline stripe
    canvas.setFillColor(AMBER)
    canvas.rect(0, h - 3.5 * mm, w, 3.5 * mm, stroke=0, fill=1)

    # Bottom hairline footer
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(15 * mm, 13 * mm, w - 15 * mm, 13 * mm)

    canvas.setFont("Helvetica", 7.2)
    canvas.setFillColor(STEEL_MUTED)
    canvas.drawString(
        15 * mm,
        8.5 * mm,
        f"OFFICIAL QUALITY DOCUMENT  |  {doc_label}  |  Ref: {ref_id}  |  Model: {model_version}",
    )
    canvas.drawRightString(w - 15 * mm, 8.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _header_block(title: str, subtitle: str, ref_id: str, right_meta: list[str]) -> Table:
    """Dark foundry official header containing the vector SteelSight logo."""
    styles = getSampleStyleSheet()
    s_doc = ParagraphStyle("DocTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=12.5, textColor=colors.white, alignment=2, leading=16)
    s_meta = ParagraphStyle("DocMeta", parent=styles["Normal"], fontSize=7.8, textColor=colors.HexColor("#CBD5E1"), alignment=2, leading=11)
    s_sub = ParagraphStyle("DocSub", parent=styles["Normal"], fontSize=7.6, textColor=colors.HexColor("#94A3B8"), leading=10)

    data = [
        [
            _steelsight_logo_drawing(scale=1.0),
            Paragraph(f"{title}<br/><font size='7.8' color='#E07A22'>{ref_id}</font>", s_doc),
        ],
        [
            Paragraph(subtitle, s_sub),
            Paragraph("<br/>".join(right_meta), s_meta),
        ],
    ]
    tbl = Table(data, colWidths=[98 * mm, 82 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), INK),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 9),
                ("LINEBELOW", (0, 1), (-1, 1), 1.5, AMBER),
            ]
        )
    )
    return tbl


def _gauge_bar_png(label: str, value: float, max_val: float, threshold: float | None = None, color_hex: str = "#E07A22") -> io.BytesIO:
    """Crisp horizontal metric gauge bar for single-strip certificate."""
    fig, ax = plt.subplots(figsize=(3.5, 0.95), dpi=180)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#E2E8F0")

    ax.barh([0], [min(value, max_val)], color=color_hex, height=0.48, zorder=2)
    if threshold is not None:
        ax.axvline(threshold, color="#0F172A", linestyle="--", linewidth=1.25, zorder=3)
        ax.text(
            threshold,
            0.34,
            f"thr {threshold:.1f}" if threshold >= 10 else f"thr {threshold:.2f}",
            fontsize=6.4,
            ha="center",
            va="bottom",
            color="#0F172A",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#F8FAFC", "edgecolor": "none"},
            zorder=4,
        )

    ax.set_xlim(0, max_val)
    ax.set_ylim(-0.38, 0.72)
    ax.set_yticks([])
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(label, fontsize=7.6, color="#0F172A", loc="left", pad=4, fontweight="bold")
    fig.tight_layout(pad=0.35)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _defect_bar_chart_png(class_counts: dict[str, int]) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(4.4, 2.35), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    items = sorted(class_counts.items(), key=lambda x: x[1]) or [("No data", 0)]
    labels = [CLASS_DISPLAY_NAMES.get(k, k) for k, _ in items]
    vals = [v for _, v in items]

    bars = ax.barh(labels, vals, color="#E07A22", height=0.56)
    max_v = max(vals, default=1) or 1
    for bar, val in zip(bars, vals):
        ax.text(val + max_v * 0.03, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=7.5, color="#0F172A", fontweight="bold")

    ax.set_title("Defects by Class", fontsize=9, fontweight="bold", color="#0F172A", loc="left", pad=6)
    ax.set_xlim(0, max_v * 1.18)
    ax.tick_params(axis="both", labelsize=7.5, colors="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _confidence_hist_png(confidences: list[float]) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(4.4, 2.35), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    arr = [c * 100.0 for c in confidences] if confidences else [0.0]
    bins = np.linspace(0, 100, 11)
    ax.hist(arr, bins=bins, color="#161B22", edgecolor="#FFFFFF", linewidth=0.6)
    ax.axvline(70, color="#E07A22", linestyle="--", linewidth=1.2)
    ax.text(68, ax.get_ylim()[1] * 0.85, "70% gate", fontsize=6.5, color="#E07A22", ha="right", fontweight="bold")

    ax.set_title("Confidence Distribution (%)", fontsize=9, fontweight="bold", color="#0F172A", loc="left", pad=6)
    ax.set_xlabel("Classifier Confidence (%)", fontsize=7.5, color="#475569")
    ax.tick_params(axis="both", labelsize=7.5, colors="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _status_colors(status: str):
    if status == "DEFECTIVE":
        return STATUS_RED, STATUS_RED_BG
    if status == "MANUAL_REVIEW":
        return STATUS_AMBER, STATUS_AMBER_BG
    return STATUS_GREEN, STATUS_GREEN_BG


def _signoff_table(left_label: str, right_label: str) -> Table:
    styles = getSampleStyleSheet()
    s_lbl = ParagraphStyle("SigLbl", parent=styles["Normal"], fontSize=7.2, textColor=STEEL_MUTED)
    s_val = ParagraphStyle("SigVal", parent=styles["Normal"], fontSize=8.5, textColor=TEXT_MAIN, fontName="Helvetica-Bold")
    tbl = Table(
        [
            [Paragraph(left_label, s_lbl), Paragraph(right_label, s_lbl), Paragraph("OFFICIAL QA STAMP", s_lbl)],
            [
                Paragraph("Signature: _______________________<br/><font size='7' color='#64748B'>Name / Employee ID</font>", s_val),
                Paragraph("Date &amp; Time: ____________________<br/><font size='7' color='#64748B'>Shift Supervisor / QA Lead</font>", s_val),
                Paragraph("<font color='#E07A22'>■</font> STEELSIGHT VERIFIED<br/><font size='6.8' color='#64748B'>Digital Audit Record</font>", s_val),
            ],
        ],
        colWidths=[62 * mm, 62 * mm, 56 * mm],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PANEL),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def generate_single_certificate_pdf(
    record: dict,
    original_image_path: str | Path | None = None,
    heatmap_b64: str | None = None,
    heatmap_path: str | Path | None = None,
    anomaly_threshold: float | None = 2.8921,
    reviews: list[dict] | None = None,
) -> bytes:
    """Generate a 1-page Official Single Strip Inspection Certificate."""
    now_utc = datetime.now(timezone.utc)
    insp_id = record.get("id", 0)
    cert_id = f"SS-CERT-{now_utc.strftime('%Y%m%d')}-{int(insp_id):04d}"
    model_version = str(record.get("model_version", DEFAULT_MODEL_VERSION))
    status = str(record.get("status", "MANUAL_REVIEW"))
    st_fg, st_bg = _status_colors(status)
    cls_key = str(record.get("predicted_class", "unknown"))
    cls_disp = CLASS_DISPLAY_NAMES.get(cls_key, cls_key)
    conf = float(record.get("confidence", 0.0))
    anom = record.get("anomaly_score")
    latency = float(record.get("latency_ms", 0.0))
    created = str(record.get("created_at", now_utc.isoformat()))[:19].replace("T", " ")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=12 * mm,
        bottomMargin=17 * mm,
        title=f"SteelSight Certificate {cert_id}",
    )

    styles = getSampleStyleSheet()
    s_h = ParagraphStyle("H", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10, textColor=INK, spaceBefore=8, spaceAfter=4)
    s_body = ParagraphStyle("B", parent=styles["Normal"], fontSize=8.2, textColor=TEXT_MAIN, leading=11.5)
    s_muted = ParagraphStyle("M", parent=styles["Normal"], fontSize=7.2, textColor=STEEL_MUTED, leading=10)
    s_verdict = ParagraphStyle("V", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11, textColor=st_fg, alignment=1)
    s_kicker = ParagraphStyle("Kick", parent=styles["Normal"], fontSize=7.2, textColor=STEEL_MUTED, leading=9, spaceAfter=2)
    s_big = ParagraphStyle("Big", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=18, textColor=INK, leading=21)

    story = [
        _header_block(
            title="SINGLE STRIP INSPECTION CERTIFICATE",
            subtitle="Automated Hot-Rolled Steel Surface Quality Assurance · Line-Side Vision Report",
            ref_id=cert_id,
            right_meta=[
                f"<b>Issued:</b> {now_utc.strftime('%Y-%m-%d %H:%M UTC')}",
                f"<b>Shift:</b> {record.get('shift', 'A')}  |  <b>Model:</b> {model_version}",
            ],
        ),
        Spacer(1, 3.5 * mm),
    ]

    # Verdict Banner
    verdict_tbl = Table(
        [
            [
                [Paragraph("DETECTED SURFACE DEFECT", s_kicker), Paragraph(cls_disp, s_big)],
                Paragraph(f"{status.replace('_', ' ')}", s_verdict),
            ]
        ],
        colWidths=[132 * mm, 48 * mm],
    )
    verdict_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), PANEL),
                ("BACKGROUND", (1, 0), (1, 0), st_bg),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("LINEBEFORE", (1, 0), (1, 0), 1.2, st_fg),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(verdict_tbl)
    story.append(Spacer(1, 3 * mm))

    # Visual Evidence: Side-by-side Original vs Grad-CAM
    story.append(Paragraph("1. Optical Inspection Evidence (Original Grayscale vs. Grad-CAM Overlay)", s_h))
    orig_el: object = Paragraph("Original image unavailable", s_muted)
    if original_image_path and Path(original_image_path).exists():
        orig_el = RLImage(str(original_image_path), width=68 * mm, height=68 * mm)

    heat_el: object = Paragraph("Heatmap unavailable", s_muted)
    if heatmap_b64:
        heat_el = RLImage(io.BytesIO(base64.b64decode(heatmap_b64)), width=68 * mm, height=68 * mm)
    elif heatmap_path and Path(heatmap_path).exists():
        heat_el = RLImage(str(heatmap_path), width=68 * mm, height=68 * mm)

    img_tbl = Table(
        [
            [orig_el, heat_el],
            [
                Paragraph("<b>Input Frame</b> · Preprocessed 200×200 grayscale", ParagraphStyle("C1", parent=s_muted, alignment=1)),
                Paragraph("<b>Grad-CAM Localization</b> · ResNet18 layer4 activation map", ParagraphStyle("C2", parent=s_muted, alignment=1)),
            ],
        ],
        colWidths=[90 * mm, 90 * mm],
    )
    img_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PANEL),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("INNERGRID", (0, 0), (-1, 0), 0.4, BORDER),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
            ]
        )
    )
    story.append(img_tbl)
    story.append(Spacer(1, 4 * mm))

    # Confidence & Anomaly Gauges
    story.append(Paragraph("2. Decision Scores &amp; Threshold Gating", s_h))
    conf_g = _gauge_bar_png(f"Classifier Confidence: {conf * 100:.1f}%", conf * 100, 100, threshold=70.0, color_hex="#E07A22")
    anom_val = float(anom) if anom is not None else 0.0
    anom_max = max(7.0, anom_val * 1.2, (anomaly_threshold or 3.0) * 1.6)
    anom_g = _gauge_bar_png(
        f"PatchCore Anomaly Score: {anom_val:.3f}" if anom is not None else "PatchCore Anomaly Score: n/a",
        anom_val,
        anom_max,
        threshold=anomaly_threshold,
        color_hex="#B45309" if (anomaly_threshold and anom_val > anomaly_threshold) else "#161B22",
    )
    gauge_tbl = Table([[RLImage(conf_g, width=84 * mm, height=21 * mm), RLImage(anom_g, width=84 * mm, height=21 * mm)]], colWidths=[90 * mm, 90 * mm])
    gauge_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PANEL),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(gauge_tbl)
    story.append(Spacer(1, 4 * mm))

    # Traceability Metadata Table
    story.append(Paragraph("3. Traceability &amp; Decision Rule Audit", s_h))
    meta_rows = [
        ["Inspection ID", f"#{insp_id}", "Production Shift", f"Shift {record.get('shift', 'A')}"],
        ["Source Filename", str(record.get("filename", "")), "Inspected At (UTC)", created],
        ["Model Version", model_version, "Inference Latency", f"{latency:.2f} ms"],
        ["Gating Policy", Paragraph("Conf &lt; 70% OR Anomaly &gt; thr", ParagraphStyle("GP", parent=s_body, fontSize=7.4)), "Result Status", status.replace("_", " ")],
    ]
    meta_tbl = Table(meta_rows, colWidths=[34 * mm, 56 * mm, 34 * mm, 56 * mm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), PANEL_ALT),
                ("BACKGROUND", (2, 0), (2, -1), PANEL_ALT),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                ("TEXTCOLOR", (0, 0), (-1, -1), TEXT_MAIN),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(meta_tbl)

    if reviews:
        story.append(Paragraph("4. Manual Review Override Log", s_h))
        rev_rows = [["Reviewer", "Corrected Class", "Note", "Logged At"]]
        for rv in reviews[:3]:
            rev_rows.append(
                [
                    str(rv.get("reviewer", "")),
                    CLASS_DISPLAY_NAMES.get(str(rv.get("corrected_class", "")), str(rv.get("corrected_class", ""))),
                    str(rv.get("note", ""))[:45],
                    str(rv.get("created_at", ""))[:19].replace("T", " "),
                ]
            )
        rev_tbl = Table(rev_rows, colWidths=[38 * mm, 34 * mm, 72 * mm, 36 * mm])
        rev_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), SLATE),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.4),
                    ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(rev_tbl)

    story.append(Spacer(1, 3.5 * mm))
    story.append(_signoff_table("INSPECTED BY (OPERATOR)", "VERIFIED BY (QUALITY HEAD)"))
    story.append(Spacer(1, 2.5 * mm))
    story.append(
        Paragraph(
            "<b>Note:</b> Auto-generated by SteelSight (ResNet18 + Grad-CAM + PatchCore-lite). "
            "PatchCore-lite currently uses a synthetic clean brushed-steel demo reference bank; refit with real OK mill strips before final production release.",
            s_muted,
        )
    )

    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_official_chrome(c, d, "Single Strip Inspection Certificate", cert_id, model_version),
        onLaterPages=lambda c, d: _draw_official_chrome(c, d, "Single Strip Inspection Certificate", cert_id, model_version),
    )
    return buf.getvalue()


def generate_batch_lot_report_pdf(
    records: Iterable[dict],
    lot_id: str | None = None,
    shift_label: str = "All shifts",
    reports_dir: Path = REPORTS_DIR,
    model_version: str = DEFAULT_MODEL_VERSION,
) -> bytes:
    """Generate a 3-page Official Batch / Lot Quality Inspection Dossier."""
    rows = list(records)
    now_utc = datetime.now(timezone.utc)
    lot = lot_id or f"SS-LOT-{now_utc.strftime('%Y%m%d-%H%M')}"

    total = len(rows)
    defective = sum(1 for r in rows if r.get("status") == "DEFECTIVE")
    manual_review = sum(1 for r in rows if r.get("status") == "MANUAL_REVIEW")
    def_rate = (defective / total * 100.0) if total else 0.0
    mr_rate = (manual_review / total * 100.0) if total else 0.0
    avg_lat = (sum(float(r.get("latency_ms", 0.0)) for r in rows) / total) if total else 0.0
    confidences = [float(r.get("confidence", 0.0)) for r in rows]

    class_counts: dict[str, int] = {}
    for r in rows:
        cls = str(r.get("predicted_class", "unknown"))
        class_counts[cls] = class_counts.get(cls, 0) + 1

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=12 * mm,
        bottomMargin=17 * mm,
        title=f"SteelSight Lot Dossier {lot}",
    )

    styles = getSampleStyleSheet()
    s_h = ParagraphStyle("H", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11, textColor=INK, spaceBefore=8, spaceAfter=4)
    s_muted = ParagraphStyle("M", parent=styles["Normal"], fontSize=7.4, textColor=STEEL_MUTED, leading=10.5)
    s_kpi_lbl = ParagraphStyle("KL", parent=styles["Normal"], fontSize=7.2, textColor=STEEL_MUTED, alignment=1)
    s_kpi_val = ParagraphStyle("KV", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=16, textColor=INK, alignment=1)

    story = [
        _header_block(
            title="BATCH / LOT QUALITY DOSSIER",
            subtitle="Bharat Steel Rolling Mills, Pune · Hot-Rolled Steel Surface Defect Audit",
            ref_id=lot,
            right_meta=[
                f"<b>Issued:</b> {now_utc.strftime('%Y-%m-%d %H:%M UTC')}",
                f"<b>Scope:</b> {shift_label}  |  <b>Model:</b> {model_version}",
            ],
        ),
        Spacer(1, 4 * mm),
    ]

    # Industrial Hero Visual Strip
    hero_path = PROJECT_ROOT / "docs" / "assets" / "steelsight_hero.jpg"
    if hero_path.exists():
        story.append(RLImage(str(hero_path), width=180 * mm, height=58 * mm))
        story.append(Spacer(1, 4 * mm))

    # Executive KPI Grid
    kpi_tbl = Table(
        [
            [
                Paragraph("TOTAL STRIPS SCANNED", s_kpi_lbl),
                Paragraph("DEFECTIVE RATE", s_kpi_lbl),
                Paragraph("MANUAL REVIEW RATE", s_kpi_lbl),
                Paragraph("MEAN LATENCY", s_kpi_lbl),
            ],
            [
                Paragraph(str(total), s_kpi_val),
                Paragraph(f"<font color='#B91C1C'>{def_rate:.1f}%</font>", s_kpi_val),
                Paragraph(f"<font color='#B45309'>{mr_rate:.1f}%</font>", s_kpi_val),
                Paragraph(f"{avg_lat:.0f} ms", s_kpi_val),
            ],
        ],
        colWidths=[45 * mm] * 4,
    )
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PANEL),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.45, BORDER),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 9),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 4 * mm))

    # Charts Side by Side
    story.append(Paragraph("1. Lot Defect &amp; Confidence Analytics", s_h))
    c1 = _defect_bar_chart_png(class_counts)
    c2 = _confidence_hist_png(confidences)
    charts_tbl = Table(
        [[RLImage(c1, width=87 * mm, height=47 * mm), RLImage(c2, width=87 * mm, height=47 * mm)]],
        colWidths=[90 * mm, 90 * mm],
    )
    charts_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(charts_tbl)
    story.append(Spacer(1, 4 * mm))

    # Lot Metadata Summary Box
    lot_meta = Table(
        [
            ["Facility", "Bharat Steel Rolling Mills, Pune", "Inspection Pipeline", "ResNet18 + Grad-CAM + PatchCore-lite"],
            ["Lot Reference", lot, "Defective / Review", f"{defective} defective  ·  {manual_review} manual review"],
            ["Shift Filter", shift_label, "Decision Threshold", "Confidence < 70% OR Anomaly > thr"],
        ],
        colWidths=[30 * mm, 60 * mm, 32 * mm, 58 * mm],
    )
    lot_meta.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), PANEL_ALT),
                ("BACKGROUND", (2, 0), (2, -1), PANEL_ALT),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(lot_meta)
    story.append(Spacer(1, 5 * mm))
    story.append(_signoff_table("LOT PREPARED BY", "APPROVED BY (PLANT QUALITY HEAD)"))

    # --- PAGE 2: TRACEABLE LOT LOG + GRAD-CAM EVIDENCE ---
    story.append(PageBreak())
    story.append(Paragraph("2. Traceable Batch Inspection Log", s_h))
    log_rows = [["ID", "Shift", "Filename", "Defect Class", "Conf.", "Anomaly", "Status", "Latency"]]
    for r in rows[:22]:
        anom = f"{float(r['anomaly_score']):.3f}" if r.get("anomaly_score") is not None else "—"
        log_rows.append(
            [
                f"#{r.get('id', '')}",
                str(r.get("shift", "A")),
                str(r.get("filename", ""))[:26],
                CLASS_DISPLAY_NAMES.get(str(r.get("predicted_class", "")), str(r.get("predicted_class", ""))),
                f"{float(r.get('confidence', 0.0)) * 100:.1f}%",
                anom,
                str(r.get("status", "")).replace("_", " "),
                f"{float(r.get('latency_ms', 0.0)):.0f} ms",
            ]
        )
    if len(log_rows) == 1:
        log_rows.append(["—", "—", "No inspections logged in this lot", "—", "—", "—", "—", "—"])

    log_tbl = Table(
        log_rows,
        colWidths=[12 * mm, 12 * mm, 45 * mm, 30 * mm, 16 * mm, 18 * mm, 30 * mm, 17 * mm],
        repeatRows=1,
    )
    log_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PANEL_ALT]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
                ("ALIGN", (4, 1), (5, -1), "RIGHT"),
                ("ALIGN", (7, 1), (7, -1), "RIGHT"),
            ]
        )
    )
    story.append(log_tbl)
    story.append(Spacer(1, 5 * mm))

    story.append(Paragraph("3. Visual Defect Localization Gallery (Grad-CAM, NEU-DET Test Split)", s_h))
    gc_dir = reports_dir / "gradcam"
    gc_files = sorted(gc_dir.glob("*.png"))[:6] if gc_dir.exists() else []
    if gc_files:
        grid_rows = []
        for i in range(0, len(gc_files), 3):
            chunk = gc_files[i : i + 3]
            imgs = [RLImage(str(fp), width=52 * mm, height=52 * mm) for fp in chunk]
            caps = []
            for fp in chunk:
                label = fp.stem
                if "pred-" in fp.stem:
                    cls_name, conf_str = fp.stem.split("pred-", 1)[1].rsplit("_", 1)
                    label = f"<b>{CLASS_DISPLAY_NAMES.get(cls_name, cls_name)}</b> · conf {conf_str}"
                caps.append(Paragraph(label, ParagraphStyle("GC", parent=s_muted, alignment=1)))
            while len(imgs) < 3:
                imgs.append("")
                caps.append("")
            grid_rows.extend([imgs, caps])
        gc_tbl = Table(grid_rows, colWidths=[60 * mm] * 3)
        gc_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("BOTTOMPADDING", (0, 1), (-1, -1), 5)]))
        story.append(gc_tbl)

    # --- PAGE 3: VERIFIED BENCHMARKS + PRODUCTION ROADMAP ---
    story.append(PageBreak())
    story.append(Paragraph("4. Verified Model Benchmarks &amp; Confusion Matrices (n = 270)", s_h))
    bench_rows = [["Model", "Version", "Accuracy", "Macro Recall", "Macro F1", "Latency (Mean / P95)"]]
    for name, label in (("hog_svm", "HOG + SVM (Baseline)"), ("resnet18", "ResNet18 (RTX 3050 GPU)")):
        fp = reports_dir / f"eval_{name}.json"
        if fp.exists():
            d = json.loads(fp.read_text(encoding="utf-8"))
            bench_rows.append(
                [
                    label,
                    d["model_version"],
                    f"{d['accuracy'] * 100:.2f}%",
                    f"{d['macro_recall'] * 100:.2f}%",
                    f"{d['macro_f1'] * 100:.2f}%",
                    f"{d['latency_ms']['mean']:.2f} / {d['latency_ms']['p95']:.2f} ms",
                ]
            )
    bench_tbl = Table(bench_rows, colWidths=[49 * mm, 20 * mm, 24 * mm, 26 * mm, 24 * mm, 37 * mm])
    bench_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PANEL_ALT]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(bench_tbl)
    story.append(Spacer(1, 4 * mm))

    cm_hog = reports_dir / "confusion_matrix_hog_svm.png"
    cm_res = reports_dir / "confusion_matrix_resnet18.png"
    if cm_hog.exists() and cm_res.exists():
        cm_tbl = Table(
            [
                [RLImage(str(cm_hog), width=84 * mm, height=72 * mm), RLImage(str(cm_res), width=84 * mm, height=72 * mm)],
                [
                    Paragraph("HOG + SVM Baseline", ParagraphStyle("CM1", parent=s_muted, alignment=1)),
                    Paragraph("ResNet18 Transfer Learning (GPU)", ParagraphStyle("CM2", parent=s_muted, alignment=1)),
                ],
            ],
            colWidths=[90 * mm, 90 * mm],
        )
        cm_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("BOX", (0, 0), (-1, -1), 0.5, BORDER), ("TOPPADDING", (0, 0), (-1, 0), 5), ("BOTTOMPADDING", (0, 1), (-1, 1), 6)]))
        story.append(cm_tbl)

    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("5. Production Deployment &amp; Next-Phase Implementation Ideas", s_h))
    s_idea_hdr = ParagraphStyle("IH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8, textColor=colors.white)
    s_idea_key = ParagraphStyle("IK", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.6, textColor=INK, leading=10)
    s_idea_val = ParagraphStyle("IV", parent=styles["Normal"], fontSize=7.6, textColor=TEXT_MAIN, leading=10.5)
    ideas = [
        ("Real OK Strip Calibration", "Capture 150–300 defect-free hot-rolled strip frames and refit PatchCore to separate true OK coils from novel or unseen defects."),
        ("Line-Scan Camera + PLC Diverter", "Stream RTSP/GigE Vision frames at mill speed and fire a PLC reject signal whenever defective or high-anomaly coils pass."),
        ("Active Learning Feedback Loop", "Use supervisor corrections stored in SQLite reviews to schedule targeted retraining when surface distributions drift."),
        ("Shift-End Auto PDF Dispatch", "Automatically email this Lot Quality Dossier at the end of Shifts A, B, and C to Quality & Dispatch teams."),
        ("Edge TensorRT Optimization", "Export ResNet18 to ONNX / TensorRT FP16 for sub-5 ms industrial IPC / Jetson Orin inference."),
    ]
    idea_rows = [
        [Paragraph("Enhancement", s_idea_hdr), Paragraph("Mill Impact & Implementation Path", s_idea_hdr)]
    ] + [[Paragraph(f"• {k}", s_idea_key), Paragraph(v, s_idea_val)] for k, v in ideas]
    idea_tbl = Table(idea_rows, colWidths=[54 * mm, 126 * mm])
    idea_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), AMBER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PANEL_ALT]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(idea_tbl)
    story.append(Spacer(1, 4 * mm))
    story.append(
        Paragraph(
            "<b>Data Integrity Statement:</b> EDA verified 0 corrupt files and 0 train/test or val/test duplicate hashes (1 raw byte-duplicate between train &amp; val). "
            "PatchCore-lite currently uses a synthetic clean brushed-steel reference bank for demo validation.",
            s_muted,
        )
    )

    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_official_chrome(c, d, "Batch / Lot Quality Dossier", lot, model_version),
        onLaterPages=lambda c, d: _draw_official_chrome(c, d, "Batch / Lot Quality Dossier", lot, model_version),
    )
    return buf.getvalue()
