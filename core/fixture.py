"""Qt-free part fixturing / alignment.

In real inspections the part is never perfectly placed. A *fixture* locks onto a
located feature (a ``pose`` from template match or object detection) and produces a
:class:`FixtureTransform` that repositions reference-frame ROIs onto the live part —
so a fixed ROI follows the part instead of the image being warped. This is the
classic machine-vision "alignment" stage, expressed as an ROI transform.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.template_matching import Pose


@dataclass(frozen=True)
class FixtureReference:
    """Golden reference pose the live part is aligned to (normalized centroid)."""

    cx_norm: float = 0.5
    cy_norm: float = 0.5
    angle_deg: float = 0.0


def reference_from_pose(pose: Pose) -> FixtureReference:
    """Capture a located pose as the golden reference frame (for 'teach' / capture)."""
    return FixtureReference(
        cx_norm=float(pose.centroid_norm[0]),
        cy_norm=float(pose.centroid_norm[1]),
        angle_deg=float(pose.angle_deg),
    )


@dataclass(frozen=True)
class FixtureTransform:
    """How to move a reference-frame ROI onto the live part.

    A reference-frame ROI point ``p`` (normalized) maps to the live frame as::

        p' = (live_cx, live_cy) + R(angle_delta_deg) · (p - (ref_cx, ref_cy))

    where the rotation is applied in pixel space (see ``core.roi.transform_roi_config``)
    so image aspect ratio does not distort it.
    """

    ref_cx: float = 0.5
    ref_cy: float = 0.5
    live_cx: float = 0.5
    live_cy: float = 0.5
    angle_delta_deg: float = 0.0


def fixture_transform(
    pose: Pose, reference: FixtureReference, *, correct_rotation: bool = True
) -> FixtureTransform:
    """Build the ROI transform that carries the reference part onto the live pose."""
    angle_delta = (float(pose.angle_deg) - float(reference.angle_deg)) if correct_rotation else 0.0
    return FixtureTransform(
        ref_cx=float(reference.cx_norm),
        ref_cy=float(reference.cy_norm),
        live_cx=float(pose.centroid_norm[0]),
        live_cy=float(pose.centroid_norm[1]),
        angle_delta_deg=angle_delta,
    )
