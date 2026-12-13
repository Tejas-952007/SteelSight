"""Parse NEU-DET XML bounding-box annotations to quantify defect area & severity."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from src.config import DATA_RAW_DIR, REPORTS_DIR


def classify_severity(area_pct: float) -> str:
    if area_pct < 5.0:
        return "Minor"
    if area_pct < 20.0:
        return "Major"
    return "Critical"


def run_bbox_severity_audit(
    neu_root: Path = DATA_RAW_DIR / "neu_det" / "NEU-DET",
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, object]:
    xml_files = sorted(neu_root.rglob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML annotation files found under {neu_root}")

    per_class_areas: dict[str, list[float]] = {}
    severity_counts = {"Minor": 0, "Major": 0, "Critical": 0}
    total_boxes = 0

    for xf in xml_files:
        tree = ET.parse(xf)
        root = tree.getroot()
        size = root.find("size")
        img_w = float(size.findtext("width", "200")) if size is not None else 200.0
        img_h = float(size.findtext("height", "200")) if size is not None else 200.0
        img_area = max(img_w * img_h, 1.0)

        for obj in root.findall("object"):
            name = (obj.findtext("name") or "unknown").strip().lower()
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            xmin = float(bnd.findtext("xmin", "0"))
            ymin = float(bnd.findtext("ymin", "0"))
            xmax = float(bnd.findtext("xmax", "0"))
            ymax = float(bnd.findtext("ymax", "0"))
            box_area = max(0.0, xmax - xmin) * max(0.0, ymax - ymin)
            area_pct = (box_area / img_area) * 100.0

            per_class_areas.setdefault(name, []).append(area_pct)
            severity_counts[classify_severity(area_pct)] += 1
            total_boxes += 1

    per_class_summary = {
        cls: {
            "boxes": len(vals),
            "mean_area_pct": round(sum(vals) / len(vals), 2),
            "max_area_pct": round(max(vals), 2),
        }
        for cls, vals in sorted(per_class_areas.items())
    }

    payload = {
        "xml_files_parsed": len(xml_files),
        "total_bounding_boxes": total_boxes,
        "severity_counts": severity_counts,
        "per_class": per_class_summary,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "bbox_severity_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_bbox_severity_audit(), indent=2))
