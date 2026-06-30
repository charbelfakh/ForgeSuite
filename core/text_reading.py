"""Qt-free OCR / barcode text reading with lazy optional backends.

Real engines are optional and imported lazily (same pattern as ForgeVision /
Ultralytics): barcodes via ``pyzbar``, OCR via ``pytesseract``. When neither is
installed, :class:`DummyTextEngine` is used so the pipeline still runs (it simply
finds nothing). Verdict matching (regex) and node wiring are fully functional
without any engine installed.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import shutil
from dataclasses import dataclass
from typing import Literal, Protocol

import cv2
import numpy as np

log = logging.getLogger("forgestation")

# Standard Windows install locations for the native Tesseract binary, used to
# auto-configure pytesseract when the executable is not on PATH (e.g. the
# UB-Mannheim "all users" installer does not always update PATH).
_TESSERACT_FALLBACK_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


def _ensure_tesseract_cmd() -> None:
    """Point pytesseract at the Tesseract binary, preferring PATH then known paths."""
    try:
        import pytesseract
    except ImportError:
        return
    configured = getattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
    # Already resolvable (on PATH or a valid absolute path) → leave it.
    if shutil.which(configured) or os.path.isfile(configured):
        return
    for candidate in _TESSERACT_FALLBACK_PATHS:
        if os.path.isfile(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return

TextMode = Literal["auto", "barcode", "qrcode", "ocr"]
MatchMode = Literal["any", "all", "none"]


@dataclass(frozen=True)
class TextResult:
    """One recovered text or code region."""

    text: str
    kind: str  # "barcode" | "ocr"
    confidence: float = 1.0
    bbox_norm: tuple[float, float, float, float] | None = None


class TextEngine(Protocol):
    """Reads text/code regions from an image."""

    def read(self, bgr: np.ndarray, *, mode: TextMode) -> list[TextResult]:
        ...


def pyzbar_available() -> bool:
    """True when the ``pyzbar`` barcode backend is importable."""
    return importlib.util.find_spec("pyzbar") is not None


def tesseract_available() -> bool:
    """True when pytesseract AND the native Tesseract binary are usable.

    The pip package alone is not enough — ``pytesseract`` shells out to a
    ``tesseract`` executable that must be installed separately and on PATH. We
    probe the real binary so the pipeline degrades gracefully (finds nothing)
    instead of raising ``TesseractNotFoundError`` mid-run.
    """
    if importlib.util.find_spec("pytesseract") is None:
        return False
    try:
        import pytesseract

        _ensure_tesseract_cmd()
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def any_engine_available() -> bool:
    return pyzbar_available() or tesseract_available()


class DummyTextEngine:
    """Fallback engine used when no real backend is installed: finds nothing.

    Keeps the pipeline runnable (and tests deterministic) without pyzbar/tesseract.
    """

    def read(self, bgr: np.ndarray, *, mode: TextMode = "auto") -> list[TextResult]:
        return []


def _read_barcodes(bgr: np.ndarray, *, include: str = "all") -> list[TextResult]:
    """Decode 1D/2D codes via pyzbar.

    *include* selects which symbologies to keep: ``"all"`` (every code),
    ``"linear"`` (1D barcodes only — excludes QR/DataMatrix), or ``"qr"`` (QR
    codes only). Each result's ``kind`` is ``"qrcode"`` for QR symbols and
    ``"barcode"`` for everything else, so callers can tell them apart.
    """
    from pyzbar import pyzbar  # lazy

    height, width = bgr.shape[:2]
    out: list[TextResult] = []
    for sym in pyzbar.decode(bgr):
        sym_type = str(getattr(sym, "type", "") or "")
        is_qr = sym_type == "QRCODE"
        if include == "linear" and is_qr:
            continue
        if include == "qr" and not is_qr:
            continue
        try:
            text = sym.data.decode("utf-8", errors="replace")
        except (AttributeError, TypeError):
            text = str(sym.data)
        rect = getattr(sym, "rect", None)
        bbox = None
        if rect is not None and width and height:
            bbox = (
                float(rect.left) / width,
                float(rect.top) / height,
                float(rect.width) / width,
                float(rect.height) / height,
            )
        kind = "qrcode" if is_qr else "barcode"
        out.append(TextResult(text=text, kind=kind, confidence=1.0, bbox_norm=bbox))
    return out


def _read_ocr(bgr: np.ndarray) -> list[TextResult]:
    import pytesseract  # lazy

    _ensure_tesseract_cmd()
    text = pytesseract.image_to_string(bgr)
    results: list[TextResult] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            results.append(TextResult(text=stripped, kind="ocr", confidence=1.0))
    return results


def read_text(
    bgr: np.ndarray,
    *,
    mode: TextMode = "auto",
    engine: TextEngine | None = None,
) -> list[TextResult]:
    """Read text/code regions from *bgr*.

    With an explicit *engine* it is used directly (tests inject a fake). Otherwise
    the real backends are used when installed: ``mode='barcode'`` uses pyzbar,
    ``'ocr'`` uses pytesseract, ``'auto'`` uses whatever is available (barcode
    first). Falls back to :class:`DummyTextEngine` (empty result) when nothing is
    installed, so the pipeline never hard-fails on a missing optional dependency.
    """
    if engine is not None:
        return engine.read(bgr, mode=mode)

    results: list[TextResult] = []
    # Each engine is isolated: in 'auto' mode a failure in one (e.g. an OCR
    # subprocess error) must not discard a successful read from the other.
    if mode in ("auto", "barcode", "qrcode"):
        # 'barcode' = 1D codes only, 'qrcode' = QR only, 'auto' = everything.
        include = {"barcode": "linear", "qrcode": "qr"}.get(mode, "all")
        if pyzbar_available():
            try:
                barcodes = _read_barcodes(bgr, include=include)
                results.extend(barcodes)
                log.info("Text Read: pyzbar found %d code(s)", len(barcodes))
            except Exception:
                log.warning("Text Read: barcode decoding failed", exc_info=True)
        else:
            log.info("Text Read: pyzbar not available — skipping codes")
    if mode in ("auto", "ocr"):
        if tesseract_available():
            try:
                ocr = _read_ocr(bgr)
                results.extend(ocr)
                log.info("Text Read: OCR found %d line(s)", len(ocr))
            except Exception:
                log.warning("Text Read: OCR failed", exc_info=True)
        elif mode == "ocr":
            log.info("Text Read: Tesseract not available — OCR skipped")
    return results


def format_text_results(results: list[TextResult]) -> str:
    """One line per recovered region: ``[kind] text`` (for the result panel)."""
    if not results:
        return "No text / codes found"
    lines = [f"[{r.kind}] {r.text}" for r in results]
    return "\n".join(lines)


def draw_text_overlay(bgr: np.ndarray, results: list[TextResult]) -> np.ndarray:
    """Return a copy of *bgr* with recovered code/text regions boxed.

    Only bounding boxes are drawn (no decoded text is burned onto the image) so
    the underlying image stays readable. The decoded strings are shown separately
    as a listing in the result panel (see ``format_text_results``).
    """
    canvas = np.ascontiguousarray(bgr.copy())
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    height, width = canvas.shape[:2]
    box_color = (90, 220, 120)

    for result in results:
        if result.bbox_norm is None:
            continue
        x, y, w, h = result.bbox_norm
        x0 = int(round(x * width))
        y0 = int(round(y * height))
        x1 = int(round((x + w) * width))
        y1 = int(round((y + h) * height))
        cv2.rectangle(canvas, (x0, y0), (x1, y1), box_color, 2)
    return canvas


def text_matches(
    results: list[TextResult],
    pattern: str,
    *,
    match_mode: MatchMode = "any",
) -> bool:
    """Apply a regex *pattern* to recovered text under a match policy (PASS rule).

    - ``any``:  PASS when at least one result matches (presence check).
    - ``all``:  PASS when there is at least one result and all match.
    - ``none``: PASS when no result matches (absence / reject check).

    An empty pattern matches everything (``any`` → PASS if any text present).
    """
    regex = re.compile(pattern)
    hits = [bool(regex.search(r.text)) for r in results]
    if match_mode == "any":
        return any(hits)
    if match_mode == "all":
        return bool(hits) and all(hits)
    if match_mode == "none":
        return not any(hits)
    raise ValueError(f"Unsupported match_mode: {match_mode!r}")
