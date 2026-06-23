"""Unit tests for export and PDF reporting (no Qt)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import BatchRunResult, ImageResult, RoiResult
from core.export import CSV_COLUMNS, export_csv, export_job_report, save_heatmap_png
from core.report_pdf import PdfExportError, export_pdf_report


def _sample_heatmap(h: int = 32, w: int = 32) -> np.ndarray:
    arr = np.linspace(0.0, 1.0, h * w, dtype=np.float32).reshape(h, w)
    return arr


def _job_metadata(**overrides) -> dict:
    base = {
        "tool": "Dummy",
        "preset": "default",
        "threshold": 0.5,
        "source_folder": "/data/images",
        "timestamp": "2026-06-20T12:00:00+00:00",
    }
    base.update(overrides)
    return base


def test_export_csv_single_image_rows(tmp_path: Path):
    results = [
        RoiResult(roi_index=0, score=0.2, passed=True, heatmap=_sample_heatmap()),
        RoiResult(roi_index=1, score=0.8, passed=False, heatmap=_sample_heatmap()),
    ]
    csv_path = tmp_path / "results.csv"
    export_csv(
        results,
        csv_path,
        _job_metadata(source_image=str(tmp_path / "part_a.png")),
    )

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert rows[0]["image filename"] == "part_a.png"
    assert rows[0]["roi index"] == "0"
    assert rows[0]["verdict"] == "PASS"
    assert rows[1]["verdict"] == "DEFECT"
    assert rows[0]["tool"] == "Dummy"


def test_export_csv_batch_image_rows(tmp_path: Path):
    results = [
        ImageResult(path=str(tmp_path / "a.png"), worst_score=0.1, passed=True, roi_results=[]),
        ImageResult(path=str(tmp_path / "b.png"), worst_score=0.9, passed=False, roi_results=[]),
    ]
    csv_path = tmp_path / "batch.csv"
    export_csv(results, csv_path, _job_metadata())

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert rows[0]["roi index"] == ""
    assert rows[1]["image filename"] == "b.png"
    assert rows[1]["verdict"] == "DEFECT"


def test_save_heatmap_png_written_and_readable(tmp_path: Path):
    path = tmp_path / "heat.png"
    save_heatmap_png(_sample_heatmap(40, 50), path)
    assert path.exists()
    img = cv2.imread(str(path))
    assert img is not None
    assert img.shape[:2] == (40, 50)


def test_export_job_report_manifest_keys(tmp_path: Path):
    results = [
        RoiResult(roi_index=0, score=0.3, passed=True, heatmap=_sample_heatmap()),
    ]
    out_dir = tmp_path / "export"
    metadata = _job_metadata(source_image=str(tmp_path / "widget.png"))
    export_job_report(metadata, results, out_dir)

    assert (out_dir / "results.csv").exists()
    assert (out_dir / "widget_roi1.png").exists()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "job_metadata" in manifest
    assert "summary" in manifest
    assert manifest["job_metadata"]["tool"] == "Dummy"
    assert manifest["summary"]["total_images"] == 1
    assert manifest["summary"]["pass_count"] == 1
    assert manifest["summary"]["defect_count"] == 0
    assert "skipped_count" in manifest["summary"]


def test_export_job_report_batch_with_skipped(tmp_path: Path):
    results = BatchRunResult(
        results=[
            ImageResult(path=str(tmp_path / "ok.png"), worst_score=0.2, passed=True, roi_results=[]),
        ],
        cancelled=False,
        skipped_count=2,
    )
    out_dir = tmp_path / "batch_export"
    export_job_report(_job_metadata(), results, out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["summary"]["skipped_count"] == 2
    assert manifest["summary"]["total_images"] == 1


def test_export_pdf_report_skips_gracefully_without_reportlab(monkeypatch, tmp_path: Path):
    import builtins

    real_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "reportlab" or name.startswith("reportlab."):
            raise ImportError("blocked for test")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    results = [RoiResult(roi_index=0, score=0.9, passed=False, heatmap=_sample_heatmap())]
    with pytest.raises(PdfExportError, match="reportlab"):
        export_pdf_report(
            _job_metadata(source_image="defect.png"),
            results,
            tmp_path / "report.pdf",
        )


@pytest.mark.skipif(
    importlib.util.find_spec("reportlab") is None,
    reason="reportlab not installed",
)
def test_export_pdf_report_writes_file(tmp_path: Path):
    results = [
        RoiResult(roi_index=0, score=0.1, passed=True, heatmap=_sample_heatmap()),
        RoiResult(roi_index=1, score=0.9, passed=False, heatmap=_sample_heatmap()),
    ]
    pdf_path = tmp_path / "report.pdf"
    export_pdf_report(
        _job_metadata(source_image="sample.png"),
        results,
        pdf_path,
    )
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 0
