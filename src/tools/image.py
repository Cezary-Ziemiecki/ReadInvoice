import math

import cv2
import numpy as np


def crop_from_center(gray: np.ndarray, ratio: float = 1.2) -> np.ndarray:
    (h, w) = gray.shape[:2]
    if h > w:
        cropped_height = min(h, int(w * ratio))
        cropped_width = w
    else:
        cropped_height = h
        cropped_width = min(w, int(h * ratio))
    offset = ((h - cropped_height) // 2, (w - cropped_width) // 2)

    return gray[offset[0]:offset[0] + cropped_height, offset[1]:offset[1] + cropped_width]

def get_angle_from_lines(gray: np.ndarray, min_length: float = 0.1, max_gap: float = 0.005):
    (h, w) = gray.shape[:2]
    edges = cv2.Canny(gray, 50, 150)
    diag = math.sqrt(h ** 2 + w ** 2)
    lines = cv2.HoughLinesP(edges, 2, math.pi / 360, threshold=100, minLineLength=min_length * diag,
                            maxLineGap=max_gap * diag)
    if lines is None:
        return gray
    horizontal_angles = []
    vertical_angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        dy = y2 - y1
        angle = (math.degrees(math.atan2(dy, dx)) + 90) % 180 - 90
        if abs(angle) < 45:
            horizontal_angles.append(angle)
        else:
            vertical_angles.append(angle)

    return np.mean(horizontal_angles if len(horizontal_angles) > len(vertical_angles) else vertical_angles)


def rotate_by_angle(gray: np.ndarray, angle) -> np.ndarray:
    (h, w) = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), float(angle), 1.0)
    return cv2.warpAffine(gray, M, (w, h))


def crop_by_contours(gray: np.ndarray) -> np.ndarray:
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    return gray[y:y + h, x:x + w]
