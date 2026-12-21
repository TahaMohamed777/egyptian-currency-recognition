"""Locate a banknote in a wider camera frame before classification."""

import cv2
import numpy as np
from PIL import Image, ImageOps


def crop_banknote(image):
    """Return a perspective-corrected rectangular note when its outline is visible."""
    rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
    height, width = rgb.shape[:2]
    scale = min(1.0, 900 / max(width, height))
    resized = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    frame_height, frame_width = resized.shape[:2]
    frame_area = frame_width * frame_height
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 100)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # On a contrasting plain surface, color segmentation can recover weak note edges.
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[:12].reshape(-1, 3), lab[-12:].reshape(-1, 3),
                             lab[:, :12].reshape(-1, 3), lab[:, -12:].reshape(-1, 3)])
    background = np.median(border, axis=0)
    border_distance = np.linalg.norm(border - background, axis=1)
    if np.mean(border_distance < 22) >= .65:
        distance = np.linalg.norm(lab - background, axis=2)
        mask = (distance > 22).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        foreground, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = list(contours) + list(foreground)

    best_corners = None
    best_score = 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if not .065 * frame_area <= area <= .94 * frame_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, .025 * perimeter, True)
        if len(corners) != 4 or not cv2.isContourConvex(corners):
            continue
        points = corners.reshape(4, 2).astype(np.float32)
        (_, _), (rect_width, rect_height), _ = cv2.minAreaRect(points)
        if min(rect_width, rect_height) < 45:
            continue
        ratio = max(rect_width, rect_height) / min(rect_width, rect_height)
        if not 1.35 <= ratio <= 3.2:
            continue
        rectangularity = area / (rect_width * rect_height)
        if rectangularity < .65:
            continue
        center = points.mean(axis=0)
        distance = np.linalg.norm((center - [frame_width / 2, frame_height / 2]) / [frame_width, frame_height])
        if distance > .35:
            continue
        score = area * rectangularity * (1 - distance)
        if score > best_score:
            best_score, best_corners = score, points

    if best_corners is None:
        return None

    # Order the corners clockwise and straighten perspective using the original pixels.
    center = best_corners.mean(axis=0)
    angles = np.arctan2(best_corners[:, 1] - center[1], best_corners[:, 0] - center[0])
    points = best_corners[np.argsort(angles)] / scale
    points = np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)
    top_left, top_right, bottom_right, bottom_left = points
    note_width = max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
    note_height = max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
    output_width = max(2, int(note_width))
    output_height = max(2, int(note_height))
    target = np.float32([[0, 0], [output_width - 1, 0], [output_width - 1, output_height - 1], [0, output_height - 1]])
    matrix = cv2.getPerspectiveTransform(points.astype(np.float32), target)
    note = cv2.warpPerspective(rgb, matrix, (output_width, output_height))
    if note.shape[0] > note.shape[1]:
        note = cv2.rotate(note, cv2.ROTATE_90_CLOCKWISE)
    return Image.fromarray(note)


def center_crop(image, fraction):
    """Keep the central portion of the camera frame."""
    width, height = image.size
    margin_x = int(width * (1 - fraction) / 2)
    margin_y = int(height * (1 - fraction) / 2)
    return image.crop((margin_x, margin_y, width - margin_x, height - margin_y))


def orientation_predictions(image, model):
    """Evaluate rotations and mirrored webcam images in one small model batch."""
    square = image.resize((128, 128), Image.Resampling.BILINEAR)
    pixels = np.asarray(square, dtype=np.float32)
    batch = np.stack([np.rot90(view, turn) for view in (pixels, np.fliplr(pixels)) for turn in range(4)])
    return model.predict(batch, verbose=0)


def predict_camera(image, model, labels):
    image = ImageOps.exif_transpose(image).convert('RGB')
    crop = crop_banknote(image)
    if crop is not None:
        probabilities = orientation_predictions(crop, model)
        scores = probabilities.max(axis=0)
        ranking = np.argsort(scores)
        winner, runner_up = int(ranking[-1]), int(ranking[-2])
        confidence = float(scores[winner])
        # If different orientations strongly favor different classes, request a retake.
        accepted = confidence >= .80 and confidence - scores[runner_up] >= .12
        return labels[winner], confidence, accepted, crop, True

    # If localization fails, compare the full image with a tighter central crop.
    inner = center_crop(image, .75)
    full_scores = orientation_predictions(image, model).max(axis=0)
    inner_scores = orientation_predictions(inner, model).max(axis=0)
    winner = int(np.argmax(inner_scores))
    confidence = float(min(full_scores[winner], inner_scores[winner]))
    # Without a reliable outline, require very strong agreement before speaking a value.
    accepted = winner == int(np.argmax(full_scores)) and confidence >= .97
    return labels[winner], confidence, accepted, inner, False
