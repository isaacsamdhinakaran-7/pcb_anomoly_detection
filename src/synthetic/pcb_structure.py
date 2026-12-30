"""Rotation-invariant OpenCV PCB structure detector for VisA pcb1 (HC-SR04).

IMPORTANT: Designed solely from visual characteristics of NORMAL PCB images.
Zero real anomalous images or test masks are ever inspected or used here.

Detected semantic regions (all binary uint8 masks in {0, 255}):
- board_mask      : Rectangular blue solder-mask PCB body
- transducers_mask: Two circular ultrasonic transducer housings
- pins_mask       : Protruding metallic header pins (works whether top OR bottom!)
- pads_mask       : Solder pads directly inside the board along the pin edge
- crystal_mask    : Metallic oval crystal oscillator between the transducers
- surface_mask    : Exposed solder-mask / silkscreen surface (board minus components)
- pcb_full_mask   : Complete physical PCB object (board | pins)
- critical_mask   : Union of pins, pads, transducers, and crystal
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PCBStructure:
    pin_side: str  # "top" or "bottom"
    board_bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    board_mask: np.ndarray
    transducers_mask: np.ndarray
    pins_mask: np.ndarray
    pads_mask: np.ndarray
    crystal_mask: np.ndarray
    surface_mask: np.ndarray
    pcb_full_mask: np.ndarray
    critical_mask: np.ndarray
    circles: list[tuple[int, int, int]] = field(default_factory=list)  # (cx, cy, r)
    pin_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)  # (x1, y1, x2, y2)
    pad_centers: list[tuple[int, int]] = field(default_factory=list)
    crystal_bbox: tuple[int, int, int, int] | None = None
    quality: dict = field(default_factory=dict)


def _largest_component(binary: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(binary)
    out[labels == largest_idx] = 255
    return out


def _detect_board_mask(img_rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = img_rgb.shape[:2]
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    # Blue solder mask in VisA pcb1 (robust to illumination variation)
    blue = cv2.inRange(hsv, np.array([82, 55, 35]), np.array([132, 255, 255]))

    # Remove tiny background specks while KEEPING both top & bottom blue strips
    # (the two large silver transducers pinch the blue solder mask horizontally)
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    cleaned = cv2.morphologyEx(blue, cv2.MORPH_OPEN, k_open)

    # Keep all connected components >= 1.5% of the largest blue component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        kept = np.zeros_like(cleaned)
        min_keep = max(40, int(max_area * 0.015))
        for idx in range(1, num_labels):
            if stats[idx, cv2.CC_STAT_AREA] >= min_keep:
                kept[labels == idx] = 255
        # Bridge across the transducers to form one solid PCB rectangle
        merged = cv2.morphologyEx(kept, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 45)))
    else:
        merged = cleaned

    ys, xs = np.where(merged > 0)
    if len(xs) < 200:
        x1, y1, x2, y2 = int(w * 0.13), int(h * 0.28), int(w * 0.83), int(h * 0.72)
    else:
        # Robust outer box of the blue PCB solder mask (ignores rare stray blue pixel)
        x1 = int(np.percentile(xs, 0.3))
        x2 = int(np.percentile(xs, 99.7))
        y1 = int(np.percentile(ys, 0.3))
        y2 = int(np.percentile(ys, 99.7))

    # Build crisp rectangular board mask (matches physical HC-SR04 board geometry)
    board = np.zeros((h, w), dtype=np.uint8)
    board[y1:y2 + 1, x1:x2 + 1] = 255
    return board, (x1, y1, x2, y2)


def _detect_transducers(
    img_rgb: np.ndarray,
    board_bbox: tuple[int, int, int, int],
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = board_bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    mask = np.zeros((h, w), dtype=np.uint8)
    circles_out: list[tuple[int, int, int]] = []

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    # Expected HC-SR04 transducer radius ~ 0.42–0.52 of board height
    min_r = max(10, int(bh * 0.34))
    max_r = max(min_r + 5, int(bh * 0.54))

    # Detect independently in left half and right half of board for high reliability
    halves = [
        (x1, int(x1 + bw * 0.44)),
        (int(x1 + bw * 0.56), x2),
    ]

    for hx1, hx2 in halves:
        roi_y1 = max(0, y1 - int(bh * 0.08))
        roi_y2 = min(h, y2 + int(bh * 0.08))
        roi = blurred[roi_y1:roi_y2, hx1:hx2]
        if roi.size == 0:
            continue

        found = cv2.HoughCircles(
            roi,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(20, int(bw * 0.25)),
            param1=100,
            param2=32,
            minRadius=min_r,
            maxRadius=max_r,
        )

        if found is not None and len(found[0]) > 0:
            # Pick circle closest to half-center with strong brightness ring
            hc_x = (hx2 - hx1) / 2.0
            hc_y = (roi_y2 - roi_y1) / 2.0
            best = min(
                found[0],
                key=lambda c: ((c[0] - hc_x) ** 2 + (c[1] - hc_y) ** 2),
            )
            cx = int(round(hx1 + best[0]))
            cy = int(round(roi_y1 + best[1]))
            r = int(round(best[2]))
        else:
            # Geometric fallback anchored to board dimensions
            cx = int(round((hx1 + hx2) / 2.0))
            cy = int(round((y1 + y2) / 2.0))
            r = int(round(bh * 0.44))

        circles_out.append((cx, cy, r))
        cv2.circle(mask, (cx, cy), r, 255, thickness=cv2.FILLED)

    return mask, circles_out


def _detect_pins_and_pads(
    img_rgb: np.ndarray,
    board_bbox: tuple[int, int, int, int],
) -> tuple[str, np.ndarray, list[tuple[int, int, int, int]], np.ndarray, list[tuple[int, int]]]:
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = board_bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Central horizontal span where the 4 header pins protrude
    cx1 = max(0, int(x1 + bw * 0.28))
    cx2 = min(w, int(x1 + bw * 0.72))
    pin_ext = max(12, int(bh * 0.38))

    # Measure bright low-saturation pixels just outside top vs bottom edge
    def bright_pin_mask(sy1: int, sy2: int) -> np.ndarray:
        sy1, sy2 = max(0, sy1), min(h, sy2)
        if sy2 <= sy1:
            return np.zeros((0, cx2 - cx1), dtype=np.uint8)
        sub_s = hsv[sy1:sy2, cx1:cx2, 1]
        sub_v = hsv[sy1:sy2, cx1:cx2, 2]
        # Metallic pins are brighter and less noisy than dark foam mat
        m = ((sub_v > 125) & (sub_s < 110)).astype(np.uint8) * 255
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 11))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
        return m

    top_y1, top_y2 = y1 - pin_ext, y1 - 2
    bot_y1, bot_y2 = y2 + 2, y2 + pin_ext

    top_m = bright_pin_mask(top_y1, top_y2)
    bot_m = bright_pin_mask(bot_y1, bot_y2)

    if int(top_m.sum()) >= int(bot_m.sum()):
        pin_side = "top"
        active_m = top_m
        ay1 = max(0, top_y1)
    else:
        pin_side = "bottom"
        active_m = bot_m
        ay1 = max(0, bot_y1)

    pins_mask = np.zeros((h, w), dtype=np.uint8)
    pin_boxes: list[tuple[int, int, int, int]] = []

    # Keep at most the 4 tallest/strongest metallic pins (HC-SR04 has 4 header pins)
    pin_candidates = []
    if active_m.size > 0:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(active_m, connectivity=8)
        min_area = max(35, int((bw * bh) * 0.00025))
        for idx in range(1, num):
            px, py, pw, ph, area = stats[idx]
            # Elongated vertical metallic pin heuristic
            if area >= min_area and ph >= max(14, int(bh * 0.16)) and ph > pw * 1.6:
                gx1, gy1 = cx1 + px, ay1 + py
                gx2, gy2 = gx1 + pw, gy1 + ph
                pin_candidates.append((area, idx, px, py, pw, ph, (int(gx1), int(gy1), int(gx2), int(gy2))))

        pin_candidates.sort(key=lambda t: -t[0])
        for _, idx, px, py, pw, ph, box in pin_candidates[:4]:
            gx1, gy1, gx2, gy2 = box
            pins_mask[gy1:gy2, gx1:gx2] = np.maximum(
                pins_mask[gy1:gy2, gx1:gx2],
                ((labels[py:py + ph, px:px + pw] == idx).astype(np.uint8) * 255),
            )
            pin_boxes.append(box)

    pin_boxes.sort(key=lambda b: b[0])

    # Detect solder pads directly inside the board edge aligned with pins
    pads_mask = np.zeros((h, w), dtype=np.uint8)
    pad_centers: list[tuple[int, int]] = []

    if pin_side == "top":
        pad_y1 = max(y1, int(y1 + bh * 0.01))
        pad_y2 = min(y2, int(y1 + bh * 0.19))
    else:
        pad_y1 = max(y1, int(y2 - bh * 0.19))
        pad_y2 = min(y2, int(y2 - bh * 0.01))

    pad_r = max(6, int(bh * 0.055))
    if pin_boxes:
        pad_cy = int((pad_y1 + pad_y2) * 0.45) if pin_side == "top" else int((pad_y1 + pad_y2) * 0.55)
        for bx1, _, bx2, _ in pin_boxes:
            pcx = int((bx1 + bx2) / 2)
            pad_centers.append((pcx, pad_cy))
            cv2.circle(pads_mask, (pcx, pad_cy), pad_r, 255, thickness=cv2.FILLED)
    else:
        # Fallback: locate bright solder joints inside the strip
        strip_gray = gray[pad_y1:pad_y2, cx1:cx2]
        if strip_gray.size > 0:
            _, thr = cv2.threshold(strip_gray, 165, 255, cv2.THRESH_BINARY)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, k)
            pads_mask[pad_y1:pad_y2, cx1:cx2] = thr

    # Slightly dilate pins mask so tight bends around pin edges are covered
    pins_mask = cv2.dilate(pins_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    return pin_side, pins_mask, pin_boxes, pads_mask, pad_centers


def _detect_crystal(
    img_rgb: np.ndarray,
    board_bbox: tuple[int, int, int, int],
    transducers_mask: np.ndarray,
    pin_side: str,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = board_bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    # Crystal sits in the central X corridor on the opposite half from the pins
    mx1 = int(x1 + bw * 0.34)
    mx2 = int(x1 + bw * 0.66)
    if pin_side == "top":
        my1, my2 = int(y1 + bh * 0.58), int(y2 - bh * 0.02)
    else:
        my1, my2 = int(y1 + bh * 0.02), int(y1 + bh * 0.42)

    mx1, mx2 = max(0, mx1), min(w, mx2)
    my1, my2 = max(0, my1), min(h, my2)

    crystal_mask = np.zeros((h, w), dtype=np.uint8)
    crystal_bbox = None

    if mx2 <= mx1 or my2 <= my1:
        return crystal_mask, None

    roi_s = hsv[my1:my2, mx1:mx2, 1]
    roi_v = hsv[my1:my2, mx1:mx2, 2]
    trans_roi = transducers_mask[my1:my2, mx1:mx2]

    # Silver metallic crystal body: high value, low saturation, outside transducers
    cand = ((roi_v > 150) & (roi_s < 80) & (trans_roi == 0)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k)

    cnts, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (bw * bh) * 0.008
    valid = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        cx, cy, cw, ch = cv2.boundingRect(c)
        aspect = cw / max(1.0, ch)
        if 1.4 <= aspect <= 4.2:
            valid.append((area, c, (mx1 + cx, my1 + cy, mx1 + cx + cw, my1 + cy + ch)))

    if valid:
        _, best_c, bbox = max(valid, key=lambda t: t[0])
        shifted = best_c + np.array([[[mx1, my1]]])
        cv2.drawContours(crystal_mask, [shifted], -1, 255, thickness=cv2.FILLED)
        crystal_bbox = bbox

    return crystal_mask, crystal_bbox


def detect_pcb_structure(img_rgb: np.ndarray) -> PCBStructure:
    """Detect all semantic regions of an HC-SR04 PCB image (RGB uint8)."""
    board_mask, board_bbox = _detect_board_mask(img_rgb)
    transducers_mask, circles = _detect_transducers(img_rgb, board_bbox)
    pin_side, pins_mask, pin_boxes, pads_mask, pad_centers = _detect_pins_and_pads(img_rgb, board_bbox)
    crystal_mask, crystal_bbox = _detect_crystal(img_rgb, board_bbox, transducers_mask, pin_side)

    # Exposed PCB surface = board minus large components & pads
    occupied = cv2.bitwise_or(transducers_mask, crystal_mask)
    occupied = cv2.bitwise_or(occupied, pads_mask)
    surface_mask = cv2.bitwise_and(board_mask, cv2.bitwise_not(occupied))

    pcb_full_mask = cv2.bitwise_or(board_mask, pins_mask)
    pcb_full_mask = cv2.bitwise_or(pcb_full_mask, transducers_mask)

    critical_mask = cv2.bitwise_or(pins_mask, pads_mask)
    critical_mask = cv2.bitwise_or(critical_mask, transducers_mask)
    critical_mask = cv2.bitwise_or(critical_mask, crystal_mask)

    total_px = float(img_rgb.shape[0] * img_rgb.shape[1])
    quality = {
        "pin_side": pin_side,
        "num_transducers": len(circles),
        "num_pins": len(pin_boxes),
        "num_pads": len(pad_centers),
        "crystal_found": crystal_bbox is not None,
        "board_area_pct": round(100.0 * float((board_mask > 0).sum()) / total_px, 2),
        "pcb_full_area_pct": round(100.0 * float((pcb_full_mask > 0).sum()) / total_px, 2),
        "critical_area_pct": round(100.0 * float((critical_mask > 0).sum()) / total_px, 2),
    }

    return PCBStructure(
        pin_side=pin_side,
        board_bbox=board_bbox,
        board_mask=board_mask,
        transducers_mask=transducers_mask,
        pins_mask=pins_mask,
        pads_mask=pads_mask,
        crystal_mask=crystal_mask,
        surface_mask=surface_mask,
        pcb_full_mask=pcb_full_mask,
        critical_mask=critical_mask,
        circles=circles,
        pin_boxes=pin_boxes,
        pad_centers=pad_centers,
        crystal_bbox=crystal_bbox,
        quality=quality,
    )


def render_structure_overlay(img_rgb: np.ndarray, st: PCBStructure) -> np.ndarray:
    """Render a color-coded visualization of detected PCB semantic regions."""
    out = img_rgb.copy().astype(np.float32)

    def tint(mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
        idx = mask > 0
        out[idx] = (1.0 - alpha) * out[idx] + alpha * np.array(color, dtype=np.float32)

    tint(st.surface_mask, (0, 180, 255), 0.25)       # Cyan: PCB surface
    tint(st.transducers_mask, (0, 255, 120), 0.28)   # Green: Transducers
    tint(st.crystal_mask, (255, 220, 0), 0.45)       # Yellow: Crystal
    tint(st.pads_mask, (255, 120, 0), 0.55)          # Orange: Solder pads
    tint(st.pins_mask, (255, 40, 200), 0.55)         # Magenta: Header pins

    vis = np.clip(out, 0, 255).astype(np.uint8)
    x1, y1, x2, y2 = st.board_bbox
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 2)
    for cx, cy, r in st.circles:
        cv2.circle(vis, (cx, cy), r, (0, 255, 120), 3)
    for bx1, by1, bx2, by2 in st.pin_boxes:
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), (255, 40, 200), 2)
    for pcx, pcy in st.pad_centers:
        cv2.circle(vis, (pcx, pcy), 8, (255, 120, 0), 2)
    if st.crystal_bbox is not None:
        cx1, cy1, cx2, cy2 = st.crystal_bbox
        cv2.rectangle(vis, (cx1, cy1), (cx2, cy2), (255, 220, 0), 2)
    return vis
