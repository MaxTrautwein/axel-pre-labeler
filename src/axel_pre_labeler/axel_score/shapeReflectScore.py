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



    def scores(self, cxs: list[int | float], cy, radius: np.float64):
        reflect = self.reflect.scores(cxs, cy, radius) * self.reflect.score_confidence()
        shape = self.shape.scores(cxs, cy, radius) * self.shape.score_confidence()

        return reflect + shape * self.shape_w

    def post_load_Calc(self):
        self.reflect.post_load_Calc()
        self.shape.post_load_Calc()

    def get_tune_parameters(self) -> list[tuple[object, str, float, float, float, float]]:
        ret = self.reflect.get_tune_parameters()
        ret.extend(self.shape.get_tune_parameters())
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