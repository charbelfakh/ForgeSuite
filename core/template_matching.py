"""ORB-based template matching with cached feature artifacts (Qt-free)."""

from __future__ import annotations

import base64
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from core.asset_paths import resolve_asset_path

if TYPE_CHECKING:
    from core import NormRect


@dataclass(frozen=True)
class Match:
    """One template instance recovered in a scene image."""

    bbox_norm: tuple[float, float, float, float]
    centroid_norm: tuple[float, float]
    angle_deg: float
    scale: float
    score: float
    inlier_count: int


@dataclass(frozen=True)
class Pose:
    """Pose of the best match (centroid, rotation, scale)."""

    centroid_norm: tuple[float, float]
    angle_deg: float
    scale: float


@dataclass
class TemplateArtifact:
    """Prepared template image and cached detector features."""

    template_bgr: np.ndarray
    detector_id: str
    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray
    orb_params: "OrbDetectorParams | None" = None


@dataclass(frozen=True)
class OrbDetectorParams:
    """ORB settings used for both template preparation and scene detection."""

    nfeatures: int = 2000
    scale_factor: float = 1.2
    nlevels: int = 8
    edge_threshold: int = 31
    first_level: int = 0
    wta_k: int = 2
    score_type: int = cv2.ORB_HARRIS_SCORE
    patch_size: int = 31
    fast_threshold: int = 20


def default_orb_params() -> OrbDetectorParams:
    """Production ORB defaults: OpenCV thresholds, higher nfeatures for homography."""
    return OrbDetectorParams()


def orb_params_from_config(config: dict) -> OrbDetectorParams:
    """Build ORB params from node/tool config, falling back to production defaults."""
    defaults = default_orb_params()
    return OrbDetectorParams(
        nfeatures=int(config.get("orb_nfeatures", defaults.nfeatures)),
        scale_factor=float(config.get("orb_scale_factor", defaults.scale_factor)),
        nlevels=int(config.get("orb_nlevels", defaults.nlevels)),
        edge_threshold=int(config.get("orb_edge_threshold", defaults.edge_threshold)),
        first_level=int(config.get("orb_first_level", defaults.first_level)),
        wta_k=int(config.get("orb_wta_k", defaults.wta_k)),
        score_type=int(config.get("orb_score_type", defaults.score_type)),
        patch_size=int(config.get("orb_patch_size", defaults.patch_size)),
        fast_threshold=int(config.get("orb_fast_threshold", defaults.fast_threshold)),
    )


def orb_params_to_config(params: OrbDetectorParams) -> dict[str, int | float]:
    return {
        "orb_nfeatures": params.nfeatures,
        "orb_scale_factor": params.scale_factor,
        "orb_nlevels": params.nlevels,
        "orb_edge_threshold": params.edge_threshold,
        "orb_first_level": params.first_level,
        "orb_wta_k": params.wta_k,
        "orb_score_type": params.score_type,
        "orb_patch_size": params.patch_size,
        "orb_fast_threshold": params.fast_threshold,
    }


def _create_detector(
    detector_id: str,
    orb_params: OrbDetectorParams | None = None,
) -> cv2.Feature2D:
    if detector_id == "orb":
        params = orb_params or default_orb_params()
        return cv2.ORB_create(
            nfeatures=params.nfeatures,
            scaleFactor=params.scale_factor,
            nlevels=params.nlevels,
            edgeThreshold=params.edge_threshold,
            firstLevel=params.first_level,
            WTA_K=params.wta_k,
            scoreType=params.score_type,
            patchSize=params.patch_size,
            fastThreshold=params.fast_threshold,
        )
    if detector_id == "sift":
        return cv2.SIFT_create()
    raise ValueError(f"Unsupported detector: {detector_id!r}")


def _matcher_for_detector(detector_id: str) -> cv2.BFMatcher:
    if detector_id == "orb":
        return cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    if detector_id == "sift":
        return cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    raise ValueError(f"Unsupported detector: {detector_id!r}")


def encode_image_b64(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode template image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_image_b64(data: str) -> np.ndarray:
    raw = base64.b64decode(data)
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode embedded template image")
    return image


def resolve_template_bgr(config: dict) -> np.ndarray:
    """Load template BGR from embedded bytes first, then optional file path."""
    embedded = str(config.get("template_image_b64", "")).strip()
    if embedded:
        return decode_image_b64(embedded)
    path = resolve_asset_path(str(config.get("template_path", "")).strip())
    if path:
        if not os.path.isfile(path):
            raise ValueError(f"Template file not found: {path!r}")
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to read template file: {path!r}")
        return image
    raise ValueError("Template matching requires template_image_b64 or template_path")


def template_roi_from_config(config: dict) -> "NormRect | None":
    """Return the normalized axis-aligned ROI used to crop the template, if stored."""
    from core import NormRect

    keys = (
        "template_roi_x",
        "template_roi_y",
        "template_roi_width",
        "template_roi_height",
    )
    if not all(k in config for k in keys):
        return None
    try:
        roi = NormRect(
            float(config["template_roi_x"]),
            float(config["template_roi_y"]),
            float(config["template_roi_width"]),
            float(config["template_roi_height"]),
        )
    except (TypeError, ValueError):
        return None
    if roi.width <= 0.0 or roi.height <= 0.0:
        return None
    return roi


def template_polygon_from_config(config: dict) -> list[tuple[float, float]] | None:
    """Return normalized polygon vertices for the template pattern, if stored."""
    raw = config.get("template_roi_points")
    if isinstance(raw, list) and len(raw) >= 3:
        points: list[tuple[float, float]] = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return None
            try:
                points.append((float(item[0]), float(item[1])))
            except (TypeError, ValueError):
                return None
        return points

    rect = template_roi_from_config(config)
    if rect is None:
        return None
    x, y, w, h = rect.x, rect.y, rect.width, rect.height
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _simplify_polygon_image(
    points_xy: np.ndarray,
    *,
    epsilon_px: float = 2.0,
) -> np.ndarray:
    if len(points_xy) < 3:
        return points_xy
    closed = points_xy.reshape(-1, 1, 2).astype(np.float32)
    simplified = cv2.approxPolyDP(closed, epsilon_px, closed=True)
    return simplified.reshape(-1, 2)


def crop_polygon_norm(
    bgr: np.ndarray,
    points_norm: list[tuple[float, float]],
    *,
    simplify_epsilon_px: float = 2.0,
) -> np.ndarray | None:
    """Crop the polygon bounding box and mask pixels outside the polygon to black."""
    if len(points_norm) < 3:
        return None
    h, w = bgr.shape[:2]
    if w < 5 or h < 5:
        return None

    pts = np.array(
        [[x * w, y * h] for x, y in points_norm],
        dtype=np.float32,
    )
    pts = _simplify_polygon_image(pts, epsilon_px=simplify_epsilon_px)
    if len(pts) < 3:
        return None

    int_pts = np.round(pts).astype(np.int32)
    x, y, rw, rh = cv2.boundingRect(int_pts)
    if rw < 5 or rh < 5:
        return None

    crop = bgr[y : y + rh, x : x + rw].copy()
    local = int_pts - np.array([x, y], dtype=np.int32)
    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(mask, [local], 255)
    crop[mask == 0] = 0
    return crop


def apply_template_polygon_to_config(
    config: dict,
    *,
    source_bgr: np.ndarray,
    points_norm: list[tuple[float, float]],
    source_path: str = "",
) -> dict:
    """Crop *source_bgr* with a free-hand polygon and embed the masked template."""
    crop = crop_polygon_norm(source_bgr, points_norm)
    if crop is None:
        raise ValueError("template pattern region is too small")
    next_config = {
        **config,
        "template_path": source_path or str(config.get("template_path", "")),
        "template_roi_points": [[float(x), float(y)] for x, y in points_norm],
    }
    for key in (
        "template_roi_x",
        "template_roi_y",
        "template_roi_width",
        "template_roi_height",
    ):
        next_config.pop(key, None)
    return embed_template_in_config(next_config, bgr=crop)


def apply_template_roi_to_config(
    config: dict,
    *,
    source_bgr: np.ndarray,
    roi: "NormRect",
    source_path: str = "",
) -> dict:
    """Crop *source_bgr* with *roi* and embed the result as the template pattern."""
    from core import NormRect, crop_norm

    if not isinstance(roi, NormRect):
        raise TypeError("roi must be a NormRect")
    crop = crop_norm(source_bgr, roi)
    if crop is None:
        raise ValueError("template pattern region is too small")
    next_config = {
        **config,
        "template_path": source_path or str(config.get("template_path", "")),
        "template_roi_x": roi.x,
        "template_roi_y": roi.y,
        "template_roi_width": roi.width,
        "template_roi_height": roi.height,
    }
    return embed_template_in_config(next_config, bgr=crop)


def embed_template_in_config(config: dict, *, bgr: np.ndarray | None = None) -> dict:
    """Return a copy of *config* with portable embedded template bytes."""
    out = dict(config)
    if bgr is not None:
        out["template_image_b64"] = encode_image_b64(bgr)
        return out
    if str(out.get("template_image_b64", "")).strip():
        return out
    image = resolve_template_bgr(out)
    out["template_image_b64"] = encode_image_b64(image)
    return out


def normalize_template_match_config(config: dict) -> None:
    """In-place: embed template bytes when only a local file path is set."""
    if str(config.get("template_image_b64", "")).strip():
        return
    path = resolve_asset_path(str(config.get("template_path", "")).strip())
    if not path or not os.path.isfile(path):
        return
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return
    config["template_image_b64"] = encode_image_b64(image)


def prepare_template(
    image_bgr: np.ndarray,
    *,
    detector: str = "orb",
    orb_params: OrbDetectorParams | None = None,
) -> TemplateArtifact:
    """Detect keypoints and compute descriptors once for a template image."""
    if image_bgr.ndim == 2:
        gray = image_bgr
        template_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    else:
        template_bgr = image_bgr
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    resolved_orb = orb_params if detector == "orb" else None
    if detector == "orb" and orb_params is None:
        resolved_orb = default_orb_params()

    feature_detector = _create_detector(detector, resolved_orb)
    keypoints, descriptors = feature_detector.detectAndCompute(gray, None)
    if descriptors is None:
        descriptors = np.zeros((0, 32 if detector == "orb" else 128), dtype=np.uint8)

    return TemplateArtifact(
        template_bgr=np.asarray(template_bgr, dtype=np.uint8).copy(),
        detector_id=detector,
        keypoints=tuple(keypoints or []),
        descriptors=descriptors,
        orb_params=resolved_orb,
    )


def _ratio_test_matches(
    template_descriptors: np.ndarray,
    scene_descriptors: np.ndarray,
    matcher: cv2.BFMatcher,
    ratio_threshold: float,
) -> list[cv2.DMatch]:
    if (
        template_descriptors.size == 0
        or scene_descriptors.size == 0
        or len(template_descriptors) < 2
    ):
        return []
    pairs = matcher.knnMatch(template_descriptors, scene_descriptors, k=2)
    good: list[cv2.DMatch] = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < ratio_threshold * second.distance:
            good.append(first)
    return good


def _pose_from_homography(homography: np.ndarray) -> tuple[float, float]:
    angle_deg = float(math.degrees(math.atan2(homography[1, 0], homography[0, 0])))
    scale = float(
        math.sqrt(homography[0, 0] ** 2 + homography[1, 0] ** 2)
    )
    return angle_deg, scale


def _match_from_homography(
    homography: np.ndarray,
    artifact: TemplateArtifact,
    scene_shape: tuple[int, ...],
    inlier_count: int,
    good_match_count: int,
) -> Match:
    height, width = scene_shape[:2]
    template_h, template_w = artifact.template_bgr.shape[:2]
    corners = np.float32(
        [[0, 0], [template_w, 0], [template_w, template_h], [0, template_h]]
    ).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, homography)
    xs = projected[:, 0, 0]
    ys = projected[:, 0, 1]
    x_min = float(xs.min())
    x_max = float(xs.max())
    y_min = float(ys.min())
    y_max = float(ys.max())
    centroid_x = (x_min + x_max) / 2.0
    centroid_y = (y_min + y_max) / 2.0
    angle_deg, scale = _pose_from_homography(homography)
    score = float(inlier_count) / float(max(good_match_count, 1))
    return Match(
        bbox_norm=(
            x_min / width,
            y_min / height,
            (x_max - x_min) / width,
            (y_max - y_min) / height,
        ),
        centroid_norm=(centroid_x / width, centroid_y / height),
        angle_deg=angle_deg,
        scale=scale,
        score=score,
        inlier_count=inlier_count,
    )


def match(
    scene_bgr: np.ndarray,
    artifact: TemplateArtifact,
    *,
    ratio_threshold: float = 0.75,
    min_inliers: int = 4,
    max_matches: int = 10,
) -> list[Match]:
    """Find template instances in *scene_bgr* using cached template features."""
    if max_matches <= 0:
        return []

    scene_gray = (
        cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY)
        if scene_bgr.ndim == 3
        else scene_bgr
    )
    detector = _create_detector(artifact.detector_id, artifact.orb_params)
    scene_keypoints, scene_descriptors = detector.detectAndCompute(scene_gray, None)
    if scene_descriptors is None or len(scene_keypoints) < min_inliers:
        return []
    if artifact.descriptors.size == 0 or len(artifact.keypoints) < min_inliers:
        return []

    matcher = _matcher_for_detector(artifact.detector_id)
    remaining = _ratio_test_matches(
        artifact.descriptors,
        scene_descriptors,
        matcher,
        ratio_threshold,
    )
    if len(remaining) < min_inliers:
        return []

    template_points = np.float32([kp.pt for kp in artifact.keypoints])
    matches_out: list[Match] = []

    for _ in range(max_matches):
        if len(remaining) < min_inliers:
            break

        src_pts = np.float32(
            [template_points[m.queryIdx] for m in remaining]
        ).reshape(-1, 1, 2)
        dst_pts = np.float32(
            [scene_keypoints[m.trainIdx].pt for m in remaining]
        ).reshape(-1, 1, 2)

        homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if homography is None or mask is None:
            break

        inlier_count = int(mask.ravel().sum())
        if inlier_count < min_inliers:
            break

        matches_out.append(
            _match_from_homography(
                homography,
                artifact,
                scene_bgr.shape,
                inlier_count,
                len(remaining),
            )
        )

        inlier_train_idxs = {
            remaining[index].trainIdx
            for index, flag in enumerate(mask.ravel())
            if flag
        }
        remaining = [m for m in remaining if m.trainIdx not in inlier_train_idxs]

    return matches_out


def best_pose(matches: list[Match]) -> Pose | None:
    """Return pose of the highest-scoring match, if any."""
    if not matches:
        return None
    best = max(matches, key=lambda item: (item.inlier_count, item.score))
    return Pose(
        centroid_norm=best.centroid_norm,
        angle_deg=best.angle_deg,
        scale=best.scale,
    )


def format_pose_output(node_id: str, pose: Pose | None) -> str:
    """Human-readable pose line for the pipeline output terminal."""
    if pose is None:
        return f"Output Pose ({node_id}) — no match"
    cx, cy = pose.centroid_norm
    return (
        f"Output Pose ({node_id}) — "
        f"centroid=({cx:.4f}, {cy:.4f})  "
        f"angle={pose.angle_deg:.2f}°  scale={pose.scale:.4f}"
    )
