"""Pure helpers for mapping normalized image coords to on-screen display rects."""

from __future__ import annotations


def letterbox_content_rect(
    image_width: int,
    image_height: int,
    target_width: int,
    target_height: int,
) -> tuple[float, float, float, float]:
    """
    Return ``(x, y, width, height)`` of the letterboxed image inside a target rect.

    Coordinates are relative to the target's top-left corner.
    """
    if image_width <= 0 or image_height <= 0 or target_width <= 0 or target_height <= 0:
        return (0.0, 0.0, float(max(target_width, 0)), float(max(target_height, 0)))

    scale = min(target_width / image_width, target_height / image_height)
    display_w = image_width * scale
    display_h = image_height * scale
    offset_x = (target_width - display_w) / 2.0
    offset_y = (target_height - display_h) / 2.0
    return (offset_x, offset_y, display_w, display_h)


def norm_point_to_display(
    x_norm: float,
    y_norm: float,
    image_width: int,
    image_height: int,
    content_rect: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Map a normalized image point to display coordinates."""
    offset_x, offset_y, display_w, display_h = content_rect
    return (offset_x + x_norm * display_w, offset_y + y_norm * display_h)


def norm_bbox_to_display_rect(
    bbox_norm: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    content_rect: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Map a normalized ``(x, y, w, h)`` bbox to display ``(x, y, w, h)``."""
    x_norm, y_norm, w_norm, h_norm = bbox_norm
    x0, y0 = norm_point_to_display(x_norm, y_norm, image_width, image_height, content_rect)
    x1, y1 = norm_point_to_display(
        x_norm + w_norm,
        y_norm + h_norm,
        image_width,
        image_height,
        content_rect,
    )
    return (x0, y0, x1 - x0, y1 - y0)


def pixel_point_to_display(
    x_px: float,
    y_px: float,
    image_width: int,
    image_height: int,
    content_rect: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Map an image pixel point to display coordinates."""
    offset_x, offset_y, display_w, display_h = content_rect
    if image_width <= 0 or image_height <= 0:
        return (offset_x, offset_y)
    return (
        offset_x + (x_px / image_width) * display_w,
        offset_y + (y_px / image_height) * display_h,
    )


def detection_box_corners_display(
    cx: float,
    cy: float,
    width_px: float,
    height_px: float,
    angle_deg: float | None,
    image_width: int,
    image_height: int,
    content_rect: tuple[float, float, float, float],
    *,
    corners_px: (
        tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
        ]
        | None
    ) = None,
) -> list[tuple[float, float]]:
    """Return four display-space corners for a detection box."""
    import math

    if corners_px is not None:
        return [
            pixel_point_to_display(
                point[0],
                point[1],
                image_width,
                image_height,
                content_rect,
            )
            for point in corners_px
        ]

    if angle_deg is None:
        x0 = cx - width_px / 2.0
        y0 = cy - height_px / 2.0
        x1 = cx + width_px / 2.0
        y1 = cy + height_px / 2.0
        return [
            pixel_point_to_display(x0, y0, image_width, image_height, content_rect),
            pixel_point_to_display(x1, y0, image_width, image_height, content_rect),
            pixel_point_to_display(x1, y1, image_width, image_height, content_rect),
            pixel_point_to_display(x0, y1, image_width, image_height, content_rect),
        ]

    from core.object_detection import geometry_angle_deg

    half_w = width_px / 2.0
    half_h = height_px / 2.0
    rad = math.radians(geometry_angle_deg(angle_deg))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    local_corners = (
        (-half_w, -half_h),
        (half_w, -half_h),
        (half_w, half_h),
        (-half_w, half_h),
    )
    corners: list[tuple[float, float]] = []
    for lx, ly in local_corners:
        x_px = cx + lx * cos_a - ly * sin_a
        y_px = cy + lx * sin_a + ly * cos_a
        corners.append(
            pixel_point_to_display(x_px, y_px, image_width, image_height, content_rect)
        )
    return corners


def _segment_midpoint(
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float]:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def _segment_length(a: tuple[float, float], b: tuple[float, float]) -> float:
    import math

    return math.hypot(b[0] - a[0], b[1] - a[1])


def detection_axis_from_corners_display(
    corners: list[tuple[float, float]],
    heading_deg: float | None = None,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """
    Return ``(center, tip, tail)`` aligned to the box long axis in display space.

    The long axis follows the drawn detection polygon. When *heading_deg* is set,
    the arrow tip points along that heading; otherwise tip follows the first
    long-axis direction (corner order 0→1 short edge when width is shorter).
    """
    import math

    if len(corners) != 4:
        raise ValueError("detection_axis_from_corners_display requires four corners")

    c0, c1, c2, c3 = corners
    center = (
        (c0[0] + c1[0] + c2[0] + c3[0]) / 4.0,
        (c0[1] + c1[1] + c2[1] + c3[1]) / 4.0,
    )
    len01 = _segment_length(c0, c1)
    len12 = _segment_length(c1, c2)
    # Short edges are opposite pairs; long axis connects their midpoints.
    if len01 <= len12:
        axis_start = _segment_midpoint(c0, c1)
        axis_end = _segment_midpoint(c2, c3)
    else:
        axis_start = _segment_midpoint(c1, c2)
        axis_end = _segment_midpoint(c3, c0)

    dx = axis_end[0] - axis_start[0]
    dy = axis_end[1] - axis_start[1]
    span = math.hypot(dx, dy)
    if span <= 0.0:
        return center, center, center

    ux = dx / span
    uy = dy / span
    half = span / 2.0
    tip = (center[0] + ux * half, center[1] + uy * half)
    tail = (center[0] - ux * half, center[1] - uy * half)

    if heading_deg is not None:
        heading_rad = math.radians(float(heading_deg) % 360.0)
        if ux * math.cos(heading_rad) + uy * math.sin(heading_rad) < 0.0:
            tip, tail = tail, tip

    return center, tip, tail


def detection_axis_display(
    cx: float,
    cy: float,
    width_px: float,
    height_px: float,
    angle_deg: float | None,
    image_width: int,
    image_height: int,
    content_rect: tuple[float, float, float, float],
    *,
    corners_px: (
        tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
        ]
        | None
    ) = None,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    """
    Return display-space ``(center, tip, tail)`` for a detection heading axis.

    The axis is derived from the same oriented box corners used for overlay drawing.
    """
    if width_px <= 0.0 or height_px <= 0.0:
        return None

    corners = detection_box_corners_display(
        cx,
        cy,
        width_px,
        height_px,
        angle_deg,
        image_width,
        image_height,
        content_rect,
        corners_px=corners_px,
    )
    return detection_axis_from_corners_display(corners, angle_deg)


def perpendicular_axis_endpoints_pixel(
    center_px: tuple[float, float],
    x_tip_px: tuple[float, float],
    half_short_px: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Return ``(y_tail, y_tip)`` on the short axis perpendicular to the X tip direction.

    ``+Y`` is a 90° clockwise rotation of ``+X`` in image coordinates (y increases downward).
    """
    import math

    center_x, center_y = center_px
    dx = float(x_tip_px[0]) - center_x
    dy = float(x_tip_px[1]) - center_y
    span = math.hypot(dx, dy)
    if span <= 0.0 or half_short_px <= 0.0:
        return center_px, center_px

    perp_x = -dy / span
    perp_y = dx / span
    y_tip = (center_x + perp_x * half_short_px, center_y + perp_y * half_short_px)
    y_tail = (center_x - perp_x * half_short_px, center_y - perp_y * half_short_px)
    return y_tail, y_tip


def _half_edge_lengths_px(
    corners_px: (
        tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
        ]
        | None
    ),
    width_px: float,
    height_px: float,
) -> tuple[float, float]:
    """Return ``(half_long, half_short)`` from box corners or model extents."""
    if corners_px is not None:
        c0, c1, c2, c3 = corners_px
        lengths = (
            _segment_length(c0, c1),
            _segment_length(c1, c2),
            _segment_length(c2, c3),
            _segment_length(c3, c0),
        )
        return max(lengths) / 2.0, min(lengths) / 2.0
    return max(width_px, height_px) / 2.0, min(width_px, height_px) / 2.0


def detection_xy_axes_pixel(
    cx: float,
    cy: float,
    width_px: float,
    height_px: float,
    angle_deg: float | None,
    *,
    corners_px: (
        tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
        ]
        | None
    ) = None,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    """
    Return ``(center, x_tail, x_tip, y_tail, y_tip)`` in image pixel space.

    ``+X`` follows the resolved *angle_deg* heading when present; otherwise image
    +X/+Y. ``+Y`` is perpendicular (90° clockwise from ``+X`` in image coordinates).
    """
    import math

    half_long, half_short = _half_edge_lengths_px(corners_px, width_px, height_px)
    center_px = (float(cx), float(cy))

    if angle_deg is not None:
        heading_rad = math.radians(float(angle_deg))
        axis_x = math.cos(heading_rad)
        axis_y = math.sin(heading_rad)
        center_x, center_y = center_px
        x_tip_px = (center_x + axis_x * half_long, center_y + axis_y * half_long)
        x_tail_px = (center_x - axis_x * half_long, center_y - axis_y * half_long)
        y_tail_px, y_tip_px = perpendicular_axis_endpoints_pixel(
            center_px,
            x_tip_px,
            half_short,
        )
        return center_px, x_tail_px, x_tip_px, y_tail_px, y_tip_px

    axis_len = max(half_long, 12.0)
    center_x, center_y = center_px
    x_tip_px = (center_x + axis_len, center_y)
    x_tail_px = (center_x - axis_len, center_y)
    y_tip_px = (center_x, center_y + axis_len)
    y_tail_px = (center_x, center_y - axis_len)
    return center_px, x_tail_px, x_tip_px, y_tail_px, y_tip_px


def detection_center_display(
    cx: float,
    cy: float,
    image_width: int,
    image_height: int,
    content_rect: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Return the detection center in display coordinates."""
    return pixel_point_to_display(cx, cy, image_width, image_height, content_rect)


def scaled_image_content_rect(image_width: int, image_height: int, pix_width: int, pix_height: int):
    """
    Content rect when a pixmap is produced by scaling an image with KeepAspectRatio
    into a target of ``pix_width`` × ``pix_height``.

    The returned rect is relative to the pixmap (typically ``(0, 0, pix_w, pix_h)``).
    """
    return letterbox_content_rect(image_width, image_height, pix_width, pix_height)
