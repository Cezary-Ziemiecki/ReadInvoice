from abc import ABC, abstractmethod

class Engine(ABC):
    @abstractmethod
    def get_plain(self, image):
        pass

    @abstractmethod
    def get_data(self, image, plain_text):
        pass

    @abstractmethod
    def get_improved_image(self, image):
        pass