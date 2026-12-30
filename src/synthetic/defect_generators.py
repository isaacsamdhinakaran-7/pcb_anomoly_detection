"""Improved Random and PCB-Aware Structure-Guided synthetic defect generators.

Both generators:
- Operate strictly on NORMAL training PCB images (zero real anomaly leakage).
- Support deterministic seeding (`np.random.Generator`).
- Return `(synthetic_rgb, exact_binary_mask, metadata_dict)`.
- Need zero external texture downloads (procedural DTD-like textures + cross-image patches),
  while optionally accepting an external DTD texture folder in Colab for full DRAEM training.
"""

from __future__ import annotations

import cv2
import numpy as np

from .pcb_structure import PCBStructure


def _generate_perlin_mask(
    h: int,
    w: int,
    rng: np.random.Generator,
    center: tuple[int, int] | None = None,
    min_scale: int = 3,
    max_scale: int = 8,
    threshold: float = 0.56,
    local_radius: int | None = None,
) -> np.ndarray:
    """Create smooth organic blob mask via multi-scale interpolated noise."""
    noise = np.zeros((h, w), dtype=np.float32)
    weights = [0.55, 0.30, 0.15]
    scales = [rng.integers(min_scale, max_scale + 1) for _ in weights]
    for wt, sc in zip(weights, scales):
        gh = max(2, int(sc))
        gw = max(2, int(sc * w / max(1, h)))
        grid = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        noise += wt * up
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)

    if center is not None and local_radius is not None:
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
        envelope = np.clip(1.0 - (dist / max(1.0, float(local_radius))) ** 2, 0.0, 1.0)
        noise = noise * (0.35 + 0.65 * envelope)
        noise[dist > local_radius * 1.15] = 0.0

    mask = (noise >= threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return mask


def _create_anomaly_texture(
    h: int,
    w: int,
    base_rgb: np.ndarray,
    alt_rgb: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize diverse DRAEM-style anomaly texture without requiring external downloads."""
    mode = str(rng.choice(["alt_image", "color_jitter", "noise_stripes", "burnt_dark", "metallic_bright"]))

    if mode == "alt_image" and alt_rgb is not None:
        tex = cv2.resize(alt_rgb, (w, h))
        # Random 90-degree rotation + channel shift so texture differs strongly from base
        k = int(rng.integers(1, 4))
        tex = np.ascontiguousarray(np.rot90(tex, k))
        tex = cv2.resize(tex, (w, h))
        hue_shift = int(rng.integers(25, 150))
        hsv = cv2.cvtColor(tex, cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.9, 1.6), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if mode == "color_jitter":
        shift = rng.uniform(0.35, 1.75, size=(1, 1, 3))
        bias = rng.integers(-60, 75, size=(1, 1, 3))
        tex = np.clip(base_rgb.astype(np.float32) * shift + bias, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(tex, (5, 5), 0)

    if mode == "noise_stripes":
        freq = float(rng.uniform(0.08, 0.35))
        angle = float(rng.uniform(0, np.pi))
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        wave = 0.5 + 0.5 * np.sin((xx * np.cos(angle) + yy * np.sin(angle)) * freq)
        c1 = rng.integers(0, 255, size=3, dtype=np.uint8)
        c2 = rng.integers(0, 255, size=3, dtype=np.uint8)
        tex = (wave[..., None] * c1 + (1.0 - wave[..., None]) * c2).astype(np.uint8)
        speck = rng.normal(0, 18, size=(h, w, 3))
        return np.clip(tex.astype(np.float32) + speck, 0, 255).astype(np.uint8)

    if mode == "burnt_dark":
        base_col = np.array([rng.integers(15, 55), rng.integers(12, 40), rng.integers(10, 35)], dtype=np.float32)
        grain = rng.normal(0, 14, size=(h, w, 3))
        return np.clip(base_col + grain, 0, 255).astype(np.uint8)

    # metallic_bright
    base_col = np.array([rng.integers(185, 240), rng.integers(185, 240), rng.integers(180, 235)], dtype=np.float32)
    grain = rng.normal(0, 16, size=(h, w, 3))
    return np.clip(base_col + grain, 0, 255).astype(np.uint8)


def _blend_mask(base: np.ndarray, texture: np.ndarray, mask: np.ndarray, beta: float) -> np.ndarray:
    """Alpha-blend anomaly texture inside mask; pixels outside remain byte-identical."""
    out = base.copy()
    idx = mask > 0
    if not np.any(idx):
        return out
    blended = (1.0 - beta) * base[idx].astype(np.float32) + beta * texture[idx].astype(np.float32)
    out[idx] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _compute_region_metrics(mask: np.ndarray, st: PCBStructure) -> dict:
    total = float(mask.shape[0] * mask.shape[1])
    pos = mask > 0
    pos_count = int(pos.sum())
    if pos_count == 0:
        return {
            "mask_area_px": 0,
            "mask_area_pct": 0.0,
            "pcb_hit_ratio": 0.0,
            "critical_hit_ratio": 0.0,
        }
    pcb_hits = int(np.sum(pos & (st.pcb_full_mask > 0)))
    crit_hits = int(np.sum(pos & (st.critical_mask > 0)))
    return {
        "mask_area_px": pos_count,
        "mask_area_pct": round(100.0 * pos_count / total, 4),
        "pcb_hit_ratio": round(pcb_hits / float(pos_count), 4),
        "critical_hit_ratio": round(crit_hits / float(pos_count), 4),
    }


def generate_random_defect(
    image_rgb: np.ndarray,
    structure: PCBStructure,
    rng: np.random.Generator,
    alt_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Improved random DRAEM-style generator (NO PCB structure guidance)."""
    h, w = image_rgb.shape[:2]
    margin = max(24, min(h, w) // 14)

    cx = int(rng.integers(margin, w - margin))
    cy = int(rng.integers(margin, h - margin))
    local_r = int(rng.integers(min(h, w) // 16, min(h, w) // 6))

    shape_mode = str(rng.choice(["perlin_blob", "irregular_poly", "random_scratch"]))
    mask = np.zeros((h, w), dtype=np.uint8)

    if shape_mode == "perlin_blob":
        mask = _generate_perlin_mask(h, w, rng, center=(cx, cy), local_radius=local_r, threshold=0.48)
    elif shape_mode == "irregular_poly":
        angles = np.linspace(0, 2 * np.pi, int(rng.integers(10, 20)), endpoint=False)
        radii = rng.integers(max(8, local_r // 3), max(12, local_r), size=len(angles))
        pts = np.array(
            [[int(np.clip(cx + r * np.cos(a), 0, w - 1)), int(np.clip(cy + r * np.sin(a), 0, h - 1))] for a, r in zip(angles, radii)],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
    else:
        # Random thin polyline anywhere on the image
        num_pts = int(rng.integers(3, 6))
        pts = [(cx, cy)]
        for _ in range(num_pts - 1):
            nx = int(np.clip(pts[-1][0] + rng.integers(-local_r, local_r), 0, w - 1))
            ny = int(np.clip(pts[-1][1] + rng.integers(-local_r, local_r), 0, h - 1))
            pts.append((nx, ny))
        thickness = max(3, int(min(h, w) * rng.uniform(0.004, 0.012)))
        cv2.polylines(mask, [np.array(pts, dtype=np.int32)], False, 255, thickness=thickness)

    if int((mask > 0).sum()) < 25:
        cv2.circle(mask, (cx, cy), max(12, local_r // 2), 255, thickness=cv2.FILLED)

    texture = _create_anomaly_texture(h, w, image_rgb, alt_rgb, rng)
    beta = float(rng.uniform(0.55, 0.95))
    synthetic = _blend_mask(image_rgb, texture, mask, beta)

    meta = {
        "generator": "random_v2",
        "defect_type": shape_mode,
        "target_region": "unconstrained",
        "beta": round(beta, 3),
        **_compute_region_metrics(mask, structure),
    }
    return synthetic, mask, meta


# ---------------------------------------------------------------------------
# Structure-Guided PCB-Aware Defect Primitives
# ---------------------------------------------------------------------------

def _defect_pin_bend(img: np.ndarray, st: PCBStructure, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    """Simulate a bent, skewed, or oxidized/missing header pin."""
    h, w = img.shape[:2]
    out = img.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    if not st.pin_boxes:
        return _defect_surface_patch(img, st, rng, region="board")

    bx1, by1, bx2, by2 = st.pin_boxes[int(rng.integers(0, len(st.pin_boxes)))]
    pw = max(6, bx2 - bx1)
    ph = max(12, by2 - by1)

    pad_x = max(8, int(pw * 0.9))
    rx1, rx2 = max(0, bx1 - pad_x), min(w, bx2 + pad_x)
    ry1, ry2 = max(0, by1 - 6), min(h, by2 + 6)

    # Estimate local dark foam background color beside the pin
    sample_left = img[ry1:ry2, max(0, rx1 - 24):rx1]
    sample_right = img[ry1:ry2, rx2:min(w, rx2 + 24)]
    samples = [s.reshape(-1, 3) for s in (sample_left, sample_right) if s.size > 0]
    bg_color = np.median(np.vstack(samples), axis=0).astype(np.uint8) if samples else np.array([75, 75, 75], dtype=np.uint8)

    pin_patch = img[by1:by2, bx1:bx2].copy()
    pin_sub_mask = st.pins_mask[by1:by2, bx1:bx2] > 0

    mode = str(rng.choice(["bend", "bend", "oxidize"]))
    if mode == "bend":
        # Clear original pin region using noisy local background
        orig_area = out[by1:by2, bx1:bx2]
        bg_fill = np.clip(
            bg_color.astype(np.float32) + rng.normal(0, 7, size=orig_area.shape),
            0,
            255,
        ).astype(np.uint8)
        out[by1:by2, bx1:bx2][pin_sub_mask] = bg_fill[pin_sub_mask]
        mask[by1:by2, bx1:bx2][pin_sub_mask] = 255

        # Warp/shear the pin strongly left or right anchored at the board edge
        direction = -1.0 if rng.random() < 0.5 else 1.0
        shear_px = direction * max(12, int(ph * rng.uniform(0.22, 0.45)))

        src = np.float32([[0, 0], [pw, 0], [0, ph], [pw, ph]])
        if st.pin_side == "top":
            # Bottom edge attaches to board; top tip bends
            dst = np.float32([[shear_px, 4], [pw + shear_px, 4], [0, ph], [pw, ph]])
        else:
            # Top edge attaches to board; bottom tip bends
            dst = np.float32([[0, 0], [pw, 0], [shear_px, ph - 4], [pw + shear_px, ph - 4]])

        shift_x = int(abs(shear_px)) + 4
        canvas_w = pw + 2 * shift_x
        M = cv2.getPerspectiveTransform(src, dst + np.float32([[shift_x, 0]]))
        warped_pin = cv2.warpPerspective(pin_patch, M, (canvas_w, ph))
        warped_m = cv2.warpPerspective((pin_sub_mask.astype(np.uint8) * 255), M, (canvas_w, ph))

        dx1 = max(0, bx1 - shift_x)
        dx2 = min(w, dx1 + canvas_w)
        cw = dx2 - dx1
        if cw > 0:
            wm = warped_m[:, :cw] > 80
            out[by1:by2, dx1:dx2][wm] = warped_pin[:, :cw][wm]
            mask[by1:by2, dx1:dx2][wm] = 255
        return out, mask, "pin_bend"

    # Darkened / burnt / oxidized pin
    tint = np.array([rng.integers(25, 65), rng.integers(20, 50), rng.integers(15, 45)], dtype=np.float32)
    out[by1:by2, bx1:bx2][pin_sub_mask] = np.clip(
        0.3 * pin_patch[pin_sub_mask].astype(np.float32) + 0.7 * tint, 0, 255
    ).astype(np.uint8)
    mask[by1:by2, bx1:bx2][pin_sub_mask] = 255
    return out, mask, "pin_oxidation"


def _defect_solder_bridge(img: np.ndarray, st: PCBStructure, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    """Simulate solder melt / bridge across adjacent metallic header pads."""
    h, w = img.shape[:2]
    out = img.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    if len(st.pad_centers) >= 2:
        idx = int(rng.integers(0, len(st.pad_centers) - 1))
        p1 = st.pad_centers[idx]
        p2 = st.pad_centers[idx + 1]
        thickness = max(14, int(abs(p2[0] - p1[0]) * rng.uniform(0.32, 0.55)))
        cv2.line(mask, p1, p2, 255, thickness=thickness)
        # Irregular molten solder bulge
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        blob = _generate_perlin_mask(h, w, rng, center=mid, local_radius=max(16, thickness), threshold=0.45)
        mask = cv2.bitwise_or(mask, blob)
    elif int((st.pads_mask > 0).sum()) > 20:
        ys, xs = np.where(st.pads_mask > 0)
        pick = int(rng.integers(0, len(xs)))
        mask = _generate_perlin_mask(h, w, rng, center=(int(xs[pick]), int(ys[pick])), local_radius=34, threshold=0.46)
    else:
        return _defect_surface_patch(img, st, rng, region="board")

    # Constrain strictly to board interior so mask stays physically plausible
    mask = cv2.bitwise_and(mask, st.board_mask)

    # Metallic molten solder texture with subtle specular highlight
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    base_silver = rng.uniform(185, 232)
    sheen = 22.0 * np.sin((xx + yy) * 0.08) + rng.normal(0, 12, size=(h, w))
    solder = np.clip(np.stack([base_silver + sheen, base_silver + sheen, base_silver + sheen - 6], axis=2), 0, 255).astype(np.uint8)
    solder = cv2.GaussianBlur(solder, (5, 5), 0)

    # Slightly darker melted edge halo
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    halo = cv2.subtract(mask, inner)

    out = _blend_mask(out, solder, inner, float(rng.uniform(0.75, 0.95)))
    burnt = np.full_like(out, [55, 50, 44], dtype=np.uint8)
    out = _blend_mask(out, burnt, halo, 0.55)
    return out, mask, "solder_melt_bridge"


def _defect_transducer_damage(
    img: np.ndarray,
    st: PCBStructure,
    rng: np.random.Generator,
    alt_rgb: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Simulate missing transducer cap, dented mesh, or heavy contamination."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if not st.circles:
        return _defect_surface_patch(img, st, rng, region="board")

    cx, cy, r = st.circles[int(rng.integers(0, len(st.circles)))]
    mode = str(rng.choice(["missing_cap", "mesh_dent", "partial_occlusion"]))

    if mode == "missing_cap":
        inner_r = max(12, int(r * rng.uniform(0.78, 0.95)))
        cv2.circle(mask, (cx, cy), inner_r, 255, thickness=cv2.FILLED)
        # Flat bright matte ceramic disk look (resembles missing sensor mesh)
        col = np.array([rng.integers(205, 240), rng.integers(205, 240), rng.integers(200, 235)], dtype=np.float32)
        tex = np.clip(col + rng.normal(0, 7, size=(h, w, 3)), 0, 255).astype(np.uint8)
        out = _blend_mask(img, tex, mask, float(rng.uniform(0.78, 0.95)))
        # Add subtle inner concentric ring artifact
        cv2.circle(out, (cx, cy), max(6, inner_r // 3), (150, 150, 148), 3)
        return out, mask, "transducer_missing_cap"

    if mode == "mesh_dent":
        dx = int(rng.integers(-int(r * 0.35), int(r * 0.35)))
        dy = int(rng.integers(-int(r * 0.35), int(r * 0.35)))
        local_r = max(18, int(r * rng.uniform(0.32, 0.58)))
        mask = _generate_perlin_mask(h, w, rng, center=(cx + dx, cy + dy), local_radius=local_r, threshold=0.45)
        circle_clip = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(circle_clip, (cx, cy), r, 255, thickness=cv2.FILLED)
        mask = cv2.bitwise_and(mask, circle_clip)
        tex = _create_anomaly_texture(h, w, img, alt_rgb, rng)
        out = _blend_mask(img, tex, mask, float(rng.uniform(0.6, 0.9)))
        return out, mask, "transducer_damage"

    # partial_occlusion
    dx = int(rng.integers(-int(r * 0.25), int(r * 0.25)))
    dy = int(rng.integers(-int(r * 0.25), int(r * 0.25)))
    axes = (max(14, int(r * rng.uniform(0.35, 0.65))), max(12, int(r * rng.uniform(0.28, 0.55))))
    cv2.ellipse(mask, (cx + dx, cy + dy), axes, float(rng.uniform(0, 180)), 0, 360, 255, thickness=cv2.FILLED)
    circle_clip = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circle_clip, (cx, cy), r, 255, thickness=cv2.FILLED)
    mask = cv2.bitwise_and(mask, circle_clip)
    dark = np.clip(rng.integers(15, 70, size=3) + rng.normal(0, 10, size=(h, w, 3)), 0, 255).astype(np.uint8)
    out = _blend_mask(img, dark, mask, float(rng.uniform(0.7, 0.92)))
    return out, mask, "transducer_occlusion"


def _defect_crystal_fault(
    img: np.ndarray,
    st: PCBStructure,
    rng: np.random.Generator,
    alt_rgb: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Simulate missing, shifted, or scorched crystal oscillator."""
    h, w = img.shape[:2]
    if st.crystal_bbox is None:
        return _defect_surface_patch(img, st, rng, region="board")

    mask = st.crystal_mask.copy()
    if rng.random() < 0.5:
        # Missing crystal replaced with blue solder-mask tone
        hsv_blue = img[st.surface_mask > 0]
        mean_blue = np.median(hsv_blue, axis=0).astype(np.float32) if len(hsv_blue) > 20 else np.array([28, 120, 165], dtype=np.float32)
        tex = np.clip(mean_blue + rng.normal(0, 8, size=(h, w, 3)), 0, 255).astype(np.uint8)
        out = _blend_mask(img, tex, mask, 0.9)
        return out, mask, "crystal_missing"

    tex = _create_anomaly_texture(h, w, img, alt_rgb, rng)
    out = _blend_mask(img, tex, mask, float(rng.uniform(0.65, 0.9)))
    return out, mask, "crystal_damaged"


def _defect_scratch(img: np.ndarray, st: PCBStructure, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    """Simulate realistic scratches across the blue solder-mask surface / silkscreen."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    ys, xs = np.where(st.surface_mask > 0)
    if len(xs) < 100:
        ys, xs = np.where(st.board_mask > 0)
    if len(xs) == 0:
        return img.copy(), mask, "empty"

    n_scratches = int(rng.integers(1, 4))
    for _ in range(n_scratches):
        pick = int(rng.integers(0, len(xs)))
        x0, y0 = int(xs[pick]), int(ys[pick])
        angle = float(rng.uniform(0, 2 * np.pi))
        length = float(rng.uniform(min(h, w) * 0.08, min(h, w) * 0.28))
        steps = int(rng.integers(4, 8))
        pts = [(x0, y0)]
        for s in range(1, steps + 1):
            jitter_a = angle + float(rng.uniform(-0.35, 0.35))
            step_len = length / steps
            nx = int(np.clip(pts[-1][0] + step_len * np.cos(jitter_a), 0, w - 1))
            ny = int(np.clip(pts[-1][1] + step_len * np.sin(jitter_a), 0, h - 1))
            pts.append((nx, ny))
        thick = max(3, int(min(h, w) * rng.uniform(0.003, 0.009)))
        cv2.polylines(mask, [np.array(pts, dtype=np.int32)], False, 255, thickness=thick)

    mask = cv2.bitwise_and(mask, st.board_mask)

    # Scratches reveal either bright bare substrate/copper or dark gouge
    if rng.random() < 0.7:
        base_col = np.array([rng.integers(190, 238), rng.integers(190, 232), rng.integers(165, 220)], dtype=np.float32)
    else:
        base_col = np.array([rng.integers(25, 65), rng.integers(25, 60), rng.integers(20, 50)], dtype=np.float32)
    tex = np.clip(base_col + rng.normal(0, 12, size=(h, w, 3)), 0, 255).astype(np.uint8)
    out = _blend_mask(img, tex, mask, float(rng.uniform(0.75, 0.95)))
    return out, mask, "surface_scratch"


def _defect_surface_patch(
    img: np.ndarray,
    st: PCBStructure,
    rng: np.random.Generator,
    alt_rgb: np.ndarray | None = None,
    region: str = "surface",
) -> tuple[np.ndarray, np.ndarray, str]:
    """Localized organic anomaly patch constrained strictly inside the PCB board."""
    h, w = img.shape[:2]
    target_m = st.surface_mask if region == "surface" and (st.surface_mask > 0).sum() > 200 else st.board_mask
    ys, xs = np.where(target_m > 0)
    if len(xs) == 0:
        return img.copy(), np.zeros((h, w), dtype=np.uint8), "empty"

    pick = int(rng.integers(0, len(xs)))
    cx, cy = int(xs[pick]), int(ys[pick])
    local_r = int(rng.integers(min(h, w) // 18, min(h, w) // 8))
    mask = _generate_perlin_mask(h, w, rng, center=(cx, cy), local_radius=local_r, threshold=0.47)
    mask = cv2.bitwise_and(mask, st.board_mask)

    tex = _create_anomaly_texture(h, w, img, alt_rgb, rng)
    out = _blend_mask(img, tex, mask, float(rng.uniform(0.6, 0.92)))
    return out, mask, "surface_patch"


def generate_structure_guided_defect(
    image_rgb: np.ndarray,
    structure: PCBStructure,
    rng: np.random.Generator,
    alt_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate a PCB-aware defect strictly grounded on detected HC-SR04 structures."""
    # Balanced sampling across key physical PCB failure regions
    choices = ["pin_bend", "solder_bridge", "transducer", "scratch", "crystal", "surface_patch"]
    probs = [0.22, 0.22, 0.22, 0.18, 0.08, 0.08]
    choice = str(rng.choice(choices, p=probs))

    if choice == "pin_bend":
        synthetic, mask, dtype = _defect_pin_bend(image_rgb, structure, rng)
        region = "pins"
    elif choice == "solder_bridge":
        synthetic, mask, dtype = _defect_solder_bridge(image_rgb, structure, rng)
        region = "pads"
    elif choice == "transducer":
        synthetic, mask, dtype = _defect_transducer_damage(image_rgb, structure, rng, alt_rgb)
        region = "transducers"
    elif choice == "scratch":
        synthetic, mask, dtype = _defect_scratch(image_rgb, structure, rng)
        region = "surface"
    elif choice == "crystal":
        synthetic, mask, dtype = _defect_crystal_fault(image_rgb, structure, rng, alt_rgb)
        region = "crystal"
    else:
        synthetic, mask, dtype = _defect_surface_patch(image_rgb, structure, rng, alt_rgb, region="surface")
        region = "surface"

    # Guarantee non-empty mask strictly inside PCB
    if int((mask > 0).sum()) < 25:
        ys, xs = np.where(structure.board_mask > 0)
        cx = int(np.median(xs)) if len(xs) > 0 else image_rgb.shape[1] // 2
        cy = int(np.median(ys)) if len(ys) > 0 else image_rgb.shape[0] // 2
        mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        r = max(12, min(image_rgb.shape[:2]) // 20)
        cv2.circle(mask, (cx, cy), r, 255, thickness=cv2.FILLED)
        mask = cv2.bitwise_and(mask, structure.board_mask)
        tex = _create_anomaly_texture(image_rgb.shape[0], image_rgb.shape[1], image_rgb, alt_rgb, rng)
        synthetic = _blend_mask(image_rgb, tex, mask, 0.85)
        dtype = "surface_patch"
        region = "board"

    meta = {
        "generator": "structure_guided",
        "defect_type": dtype,
        "target_region": region,
        "pin_side_detected": structure.pin_side,
        "num_pins_detected": structure.quality["num_pins"],
        "num_transducers_detected": structure.quality["num_transducers"],
        "crystal_found": structure.quality["crystal_found"],
        **_compute_region_metrics(mask, structure),
    }
    return synthetic, mask, meta
