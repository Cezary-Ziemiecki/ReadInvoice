from src.engines import Engine
import cv2
import numpy as np
from src.tools import crop_from_center, rotate_by_angle, crop_by_contours, plain_text_from_image, get_angle_from_lines, \
    boxes_from_image, angle_from_image


class OCVEngine(Engine):
    def get_plain(self, image):
        return plain_text_from_image(image)

    def get_data(self, image, plain_text):
        boxes = boxes_from_image(image)
        return {"boxes": boxes}

    def get_improved_image(self, image):
        gray_improved = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_cropped = crop_from_center(gray_improved, ratio=1.2)
        angle = get_angle_from_lines(gray_cropped)
        rotated = rotate_by_angle(gray_improved, angle)
        cropped = crop_by_contours(rotated)
        cropped = crop_from_center(cropped, ratio=1.61)
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        cropped = cv2.filter2D(cropped, -1, kernel)
        angle_text = angle_from_image(cropped)
        cropped = rotate_by_angle(cropped, angle_text)
        return cropped
