from src.engines import Engine
import cv2
import os
import json

class Invoice:
    def __init__(self, image_path: str, engine: Engine):
        self._image_path = image_path
        self._image = cv2.imread(self._image_path)
        self.engine = engine
        self._plain_text = None
        self._data = {}
        print(image_path)
        if self._image is not None and self.engine is not None:
            self._plain_text = self.engine.get_plain(self._image)
            self._data = self.engine.get_data(self.image, self._plain_text)
            self._image = self.engine.get_improved_image(self._image)

    @property
    def image(self):
        return self._image

    @image.setter
    def image(self, image_path):
        self._image_path = image_path
        self._image = self.engine.get_improved_image(cv2.imread(self._image_path))
        self._plain_text = self.engine.get_plain(self._image)
        self._data = self.engine.get_data(self._image, self._plain_text)

    @property
    def data(self):
        return self._data

    @property
    def plain_text(self):
        return self._plain_text

    def save_invoice(self, path):
        os.makedirs(path, exist_ok=True)
        cv2.imwrite(os.path.join(path,'invoice.png'), self._image)
        with open(os.path.join(path,'invoice.txt'), 'w', encoding='utf-8') as f:
            f.write(self._plain_text)
        with open(os.path.join(path,'data.json'), 'w', encoding='utf-8') as f:
            json.dump(self._data, f, indent=1, ensure_ascii=False)