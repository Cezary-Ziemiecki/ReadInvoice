from typing import Optional

import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = 'C:/Program Files/Tesseract-OCR/tesseract.exe'
import numpy as np


def plain_text_from_image(image: np.ndarray) -> str:
    """
    Extract plain text from an image using Tesseract OCR.

    Args:
        image: The input image from which to extract text.

    Returns:
        str: The extracted plain text.
    """
    image = Image.fromarray(image)
    return pytesseract.image_to_string(image, lang='pol')


def boxes_from_image(image: np.ndarray) -> dict:
    image = Image.fromarray(image)
    boxes = pytesseract.image_to_boxes(image, lang='pol', output_type=pytesseract.Output.DICT)

    return boxes


def angle_from_image(image: np.ndarray) -> float:
    image = Image.fromarray(image)
    data = pytesseract.image_to_data(image, lang='pol', output_type=pytesseract.Output.DICT)

    angles = []

    lines = {}
    for i, word in enumerate(data['text']):
        if word.strip():
            line_id = (data['page_num'][i], data['block_num'][i], data['par_num'][i], data['line_num'][i])
            lines.setdefault(line_id, []).append((data['left'][i], data['top'][i]))

    for coords in lines.values():
        if len(coords) > 2:  # tylko linie z min 3 punktami
            xs = [c[0] for c in coords]
            ys = [c[1] for c in coords]
            a, b = np.polyfit(xs, ys, 1)
            angle = np.degrees(np.arctan(a))
            if not np.isnan(angle):
                angles.append(angle)

    # jeśli nie mamy żadnej poprawnej linii, zwróć 0° (brak rotacji)
    if angles:
        skew_angle = float(np.median(angles))
    else:
        skew_angle = 0.0

    return skew_angle