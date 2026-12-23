"""OpenCV interactive ROI thermal measurement demo.

Draw a rectangle on a DJI R-JPEG thermal image to inspect:
1. The maximum temperature inside the drawn window.
2. The minimum temperature inside the window expanded by 1.2x around the same center.

Usage:
    python examples/opencv_roi_demo.py --image path/to/rjpeg.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from thermal_measurement import measure_float32


@dataclass(frozen=True)
class RoiStats:
    """Temperature statistics for an ROI and its expanded window."""

    inner_box_disp: tuple[int, int, int, int]
    outer_box_disp: tuple[int, int, int, int]
    inner_box_temp: tuple[int, int, int, int]
    outer_box_temp: tuple[int, int, int, int]
    max_temp: float
    max_point_disp: tuple[int, int]
    min_temp: float
    min_point_disp: tuple[int, int]


def _clamp_box(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[int, int, int, int]:
    """Clamp float coordinates to valid non-empty integer slice bounds [x1, y1, x2, y2)."""
    ix1 = max(0, min(width - 1, int(np.floor(min(x1, x2)))))
    iy1 = max(0, min(height - 1, int(np.floor(min(y1, y2)))))
    ix2 = max(ix1 + 1, min(width, int(np.ceil(max(x1, x2)))))
    iy2 = max(iy1 + 1, min(height, int(np.ceil(max(y1, y2)))))
    return ix1, iy1, ix2, iy2


def expand_box_around_center(
    box: tuple[float, float, float, float],
    scale: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Expand a box around its center by `scale` and clamp to image bounds."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    half_w = abs(x2 - x1) * 0.5 * scale
    half_h = abs(y2 - y1) * 0.5 * scale
    return _clamp_box(cx - half_w, cy - half_h, cx + half_w, cy + half_h, width, height)


def compute_roi_temperature_stats(
    temp_grid: np.ndarray,
    roi_disp: tuple[int, int, int, int],
    disp_shape: tuple[int, int],
    expand_ratio: float = 1.2,
) -> RoiStats:
    """Compute max temperature inside `roi_disp` and min temperature in the expanded box."""
    disp_h, disp_w = disp_shape
    temp_h, temp_w = temp_grid.shape

    inner_disp = _clamp_box(*roi_disp, disp_w, disp_h)
    outer_disp = expand_box_around_center(inner_disp, expand_ratio, disp_w, disp_h)

    scale_x = temp_w / disp_w
    scale_y = temp_h / disp_h

    inner_temp = _clamp_box(
        inner_disp[0] * scale_x,
        inner_disp[1] * scale_y,
        inner_disp[2] * scale_x,
        inner_disp[3] * scale_y,
        temp_w,
        temp_h,
    )
    outer_temp = _clamp_box(
        outer_disp[0] * scale_x,
        outer_disp[1] * scale_y,
        outer_disp[2] * scale_x,
        outer_disp[3] * scale_y,
        temp_w,
        temp_h,
    )

    inner_patch = temp_grid[inner_temp[1] : inner_temp[3], inner_temp[0] : inner_temp[2]]
    max_flat = int(np.argmax(inner_patch))
    max_ry, max_rx = divmod(max_flat, inner_patch.shape[1])
    max_ty = inner_temp[1] + max_ry
    max_tx = inner_temp[0] + max_rx
    max_temp = float(inner_patch[max_ry, max_rx])

    outer_patch = temp_grid[outer_temp[1] : outer_temp[3], outer_temp[0] : outer_temp[2]]
    min_flat = int(np.argmin(outer_patch))
    min_ry, min_rx = divmod(min_flat, outer_patch.shape[1])
    min_ty = outer_temp[1] + min_ry
    min_tx = outer_temp[0] + min_rx
    min_temp = float(outer_patch[min_ry, min_rx])

    max_point_disp = (
        int(round((max_tx + 0.5) / scale_x)),
        int(round((max_ty + 0.5) / scale_y)),
    )
    min_point_disp = (
        int(round((min_tx + 0.5) / scale_x)),
        int(round((min_ty + 0.5) / scale_y)),
    )

    return RoiStats(
        inner_box_disp=inner_disp,
        outer_box_disp=outer_disp,
        inner_box_temp=inner_temp,
        outer_box_temp=outer_temp,
        max_temp=max_temp,
        max_point_disp=max_point_disp,
        min_temp=min_temp,
        min_point_disp=min_point_disp,
    )


def draw_overlay(
    image: np.ndarray,
    stats: RoiStats | None,
    drag_box: tuple[int, int, int, int] | None,
    expand_ratio: float,
) -> np.ndarray:
    """Render ROI boxes, extremum markers, and temperature labels onto a copy of `image`."""
    canvas = image.copy()
    disp_h, disp_w = canvas.shape[:2]

    if drag_box is not None:
        inner = _clamp_box(*drag_box, disp_w, disp_h)
        outer = expand_box_around_center(inner, expand_ratio, disp_w, disp_h)
        cv2.rectangle(canvas, (outer[0], outer[1]), (outer[2], outer[3]), (255, 200, 0), 2)
        cv2.rectangle(canvas, (inner[0], inner[1]), (inner[2], inner[3]), (0, 0, 255), 2)
        return canvas

    if stats is None:
        cv2.putText(
            canvas,
            "Drag left mouse button to draw ROI | R: reset | Q/ESC: quit",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return canvas

    ix1, iy1, ix2, iy2 = stats.inner_box_disp
    ox1, oy1, ox2, oy2 = stats.outer_box_disp

    # Outer expanded window (cyan) & inner drawn window (red)
    cv2.rectangle(canvas, (ox1, oy1), (ox2, oy2), (255, 200, 0), 2)
    cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), (0, 0, 255), 2)

    # Max and min markers
    cv2.drawMarker(
        canvas,
        stats.max_point_disp,
        (0, 0, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=14,
        thickness=2,
    )
    cv2.drawMarker(
        canvas,
        stats.min_point_disp,
        (255, 200, 0),
        markerType=cv2.MARKER_TILTED_CROSS,
        markerSize=14,
        thickness=2,
    )

    label_max = f"Inner Max: {stats.max_temp:.2f} C"
    label_min = f"{expand_ratio:.1f}x Min: {stats.min_temp:.2f} C"
    cv2.putText(
        canvas,
        label_max,
        (ix1, max(24, iy1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        label_min,
        (ox1, min(disp_h - 10, oy2 + 24)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 200, 0),
        2,
        cv2.LINE_AA,
    )
    return canvas


def run_demo(image_path: Path, expand_ratio: float = 1.2) -> None:
    """Load an R-JPEG image and launch the interactive OpenCV ROI window."""
    jpeg_bytes = image_path.read_bytes()
    temp_flat, (temp_h, temp_w) = measure_float32(jpeg_bytes)
    temp_grid = temp_flat.reshape((temp_h, temp_w))

    image = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode JPEG image: {image_path}")

    disp_h, disp_w = image.shape[:2]
    print(f"Loaded {image_path} | visual={disp_w}x{disp_h}, thermal={temp_w}x{temp_h}")
    print("Controls: Drag left mouse button to draw ROI | R: clear | Q / ESC: quit")

    state: dict[str, object] = {
        "dragging": False,
        "start": (0, 0),
        "drag_box": None,
        "stats": None,
    }

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["start"] = (x, y)
            state["drag_box"] = (x, y, x + 1, y + 1)
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            sx, sy = state["start"]  # type: ignore[misc]
            state["drag_box"] = (sx, sy, x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["dragging"]:
            state["dragging"] = False
            sx, sy = state["start"]  # type: ignore[misc]
            state["drag_box"] = None
            stats = compute_roi_temperature_stats(
                temp_grid, (sx, sy, x, y), (disp_h, disp_w), expand_ratio=expand_ratio
            )
            state["stats"] = stats
            print(
                f"ROI disp={stats.inner_box_disp} | "
                f"Inner Max={stats.max_temp:.2f} C | "
                f"{expand_ratio:.1f}x Outer Min={stats.min_temp:.2f} C | "
                f"Delta={stats.max_temp - stats.min_temp:.2f} C"
            )

    window_name = "DJI Thermal ROI Demo"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            frame = draw_overlay(
                image,
                state["stats"],  # type: ignore[arg-type]
                state["drag_box"],  # type: ignore[arg-type]
                expand_ratio,
            )
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("r"), ord("R"), ord("c"), ord("C")):
                state["stats"] = None
                state["drag_box"] = None
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to a DJI R-JPEG thermal image.",
    )
    parser.add_argument(
        "--expand",
        type=float,
        default=1.2,
        help="Center-based expansion factor for the outer window (default: 1.2).",
    )
    args = parser.parse_args()
    if args.expand <= 0:
        parser.error("--expand must be positive")
    run_demo(args.image, expand_ratio=args.expand)


if __name__ == "__main__":
    main()
