"""Barcode region-of-interest (ROI) detector for camera and uploaded photos.

Locates a horizontal EAN-13 barcode in a larger photo, deskews small angles
(<= 20 deg), crops with ~10% side margins, and pads with white to 384x128 (3:1)
without stretching the aspect ratio.
"""
from __future__ import annotations

import cv2
import numpy as np

TARGET_W = 384
TARGET_H = 128


def is_tight_barcode(img: np.ndarray) -> bool:
    """Return True when image already looks like a tight barcode crop."""
    if img is None or img.size == 0:
        return False
    h, w = img.shape[:2]
    if h == 0:
        return False
    aspect = w / float(h)
    return 2.0 <= aspect <= 4.0 and w < 800


def pad_to_3x1(crop: np.ndarray, target_w: int = TARGET_W, target_h: int = TARGET_H) -> np.ndarray:
    """Resize crop preserving aspect ratio and pad with white to target_w x target_h."""
    ch, cw = crop.shape[:2]
    if ch == 0 or cw == 0:
        return np.full((target_h, target_w, 3), 255, dtype=np.uint8)

    scale = min(target_w / float(cw), target_h / float(ch))
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    if resized.ndim == 2:
        canvas = np.full((target_h, target_w), 255, dtype=np.uint8)
    else:
        canvas = np.full((target_h, target_w, resized.shape[2]), 255, dtype=np.uint8)

    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _normalize_min_area_rect(rect) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Normalize cv2.minAreaRect so rw >= rh and angle is in [-45, 45] degrees."""
    (cx, cy), (rw, rh), angle = rect
    if rw < rh:
        rw, rh = rh, rw
        angle += 90.0
    if angle > 45.0:
        angle -= 90.0
    elif angle < -45.0:
        angle += 90.0
    return (cx, cy), (rw, rh), angle


def find_barcode_roi(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None, bool]:
    """Locate, deskew, crop (+10% margin), and white-pad barcode to 384x128.

    Returns (crop_img, (x, y, w, h) box or None, found_flag).
    If the image is already a tight barcode crop, returns (img, (0, 0, w, h), False).
    """
    if img is None or img.size == 0:
        return img, None, False

    h, w = img.shape[:2]
    if is_tight_barcode(img):
        return img, (0, 0, w, h), False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    # Horizontal Scharr gradient (vertical bars produce strong horizontal gradient)
    grad_x = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    grad_y = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    grad = np.abs(grad_x) - 0.5 * np.abs(grad_y)
    grad = np.clip(grad, 0, 255).astype(np.uint8)

    blur_k = max(5, (int(min(w, h) * 0.012) | 1))
    blurred = cv2.GaussianBlur(grad, (blur_k, blur_k), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Wide morphological closing to merge vertical bars into a single horizontal block
    kw = max(21, int(w * 0.03) | 1)
    kh = max(5, int(h * 0.012) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    closed = cv2.erode(closed, None, iterations=2)
    closed = cv2.dilate(closed, None, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, None, False

    # Inspect largest contour candidates
    candidates = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    min_area = max(400.0, 0.001 * w * h)

    best_rect = None
    best_score = -1.0
    for cnt in candidates:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        rect = _normalize_min_area_rect(cv2.minAreaRect(cnt))
        (_, _), (rw, rh), angle = rect
        if rw < 30 or rh < 12:
            continue
        aspect = rw / float(rh)
        if not (1.3 <= aspect <= 8.0):
            continue
        if abs(angle) > 25.0:
            continue
        # Prefer large horizontal barcode-like rectangles
        score = area * (1.0 if 1.8 <= aspect <= 5.0 else 0.6)
        if score > best_score:
            best_score = score
            best_rect = rect

    if best_rect is None:
        return img, None, False

    (cx, cy), (rw, rh), angle = best_rect

    # Deskew if within 20 degrees
    if 0.5 < abs(angle) <= 20.0:
        rot_m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        border_val = (255, 255, 255) if img.ndim == 3 else 255
        work_img = cv2.warpAffine(img, rot_m, (w, h), flags=cv2.INTER_CUBIC, borderValue=border_val)
    else:
        work_img = img

    # Crop with ~10% margin on sides
    margin_x = max(8, int(round(rw * 0.10)))
    margin_y = max(6, int(round(rh * 0.10)))
    x0 = max(0, int(round(cx - rw / 2.0)) - margin_x)
    y0 = max(0, int(round(cy - rh / 2.0)) - margin_y)
    x1 = min(w, int(round(cx + rw / 2.0)) + margin_x)
    y1 = min(h, int(round(cy + rh / 2.0)) + margin_y)

    if x1 <= x0 or y1 <= y0:
        return img, None, False

    crop = work_img[y0:y1, x0:x1]
    padded = pad_to_3x1(crop, TARGET_W, TARGET_H)
    return padded, (x0, y0, x1 - x0, y1 - y0), True


def draw_roi_box(img: np.ndarray, box: tuple[int, int, int, int] | None) -> np.ndarray:
    """Return a copy of img with the detected ROI box drawn in blue."""
    vis = img.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    if box is None:
        return vis
    x, y, bw, bh = box
    thickness = max(2, min(vis.shape[0], vis.shape[1]) // 200)
    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (235, 99, 37), thickness)
    return vis
