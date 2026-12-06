import cv2
import numpy as np

from tiiny_example.ocr.pp_ocrv6.model import PPOCRv6RecModel


class HMMTextRecModel:
    def __init__(self, model_dir: str, weight_manager=None, vis_font=None):
        self.model = PPOCRv6RecModel(
            model_dir=model_dir,
            weight_manager=weight_manager,
        )
        self.vis_font = vis_font

    def __call__(self, images, return_word_box=False):
        if return_word_box:
            raise NotImplementedError("HMMTextRecModel does not support return_word_box")

        images = [self._bgr_to_rgb(image) for image in images]
        for result in self.model.recognize_batch(images):
            yield {
                "rec_text": result["rec_text"],
                "rec_score": result["rec_score"],
                "vis_font": self.vis_font,
            }

    def _bgr_to_rgb(self, image):
        image = np.asarray(image)
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        return image
