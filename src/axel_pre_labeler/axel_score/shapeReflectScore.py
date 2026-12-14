import numpy as np

from axel_pre_labeler import LableCore
from axel_pre_labeler.axel_score import shapeScore
from axel_pre_labeler.axel_score.reflectScore import ReflectScore
from axel_pre_labeler.axel_score.scoreBase import ScoreBase
from axel_pre_labeler.axel_score.shapeScore import ShapeScore


class ShapeReflectScore(ScoreBase):

    def __init__(self, lableCore: 'LableCore'):
        super().__init__(lableCore)
        self.reflect = ReflectScore(lableCore)
        self.shape = ShapeScore(lableCore)
        self.shape_w = 10
        self.reflect_scale = 100.0  # points/m² mapped to sigmoid input 1; 1 = off (old unscaled behaviour)


    def sigmoid(self, data):
        return 1 / (1 + (np.exp((-data))))

    def scores(self, cxs: list[int | float], cy, radius: np.float64):
        reflect = self.reflect.scores(cxs, cy, radius)
        shape = self.shape.scores(cxs, cy, radius)

        reflect_conf = self.reflect.score_confidence()
        shape_conf = self.shape.score_confidence()

        if shape_conf <= 0.00000001:
            return reflect

        # reflect is in points/m² and saturates the sigmoid (exactly 1.0 above ~37), reflect_scale brings it into range
        # TODO calibrate reflect_scale on real wheel densities
        return (self.sigmoid(reflect / self.reflect_scale) * reflect_conf
                + self.sigmoid(shape) * shape_conf * self.shape_w)

    def post_load_Calc(self):
        self.reflect.post_load_Calc()
        self.shape.post_load_Calc()

    def get_tune_parameters(self) -> list[tuple[object, str, float, float, float, float]]:
        ret = self.reflect.get_tune_parameters()
        ret.extend(self.shape.get_tune_parameters())
        ret.append((self, "reflect_scale", 1, 10000, 0, 10))
        return ret

    def score_confidence(self) -> float:
        return self.reflect.score_confidence() + self.shape.score_confidence() / 2

    def draw(self, ax):
        self.shape.draw(ax)
        self.reflect.draw(ax)

    def debug_info(self) -> list[str]:
        debug: list[str] = [f"{type(self).__name__} Confidence: {self.score_confidence():.2f}"]
        debug.extend(self.shape.debug_info())
        debug.extend(self.reflect.debug_info())
        return debug