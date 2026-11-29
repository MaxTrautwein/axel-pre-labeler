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


    def sigmoid(self, data):
        return 1 / (1 + (np.exp((-data))))

    def scores(self, cxs: list[int | float], cy, radius: np.float64):
        reflect = self.reflect.scores(cxs, cy, radius)
        shape = self.shape.scores(cxs, cy, radius)

        reflect_conf = self.reflect.score_confidence()
        shape_conf = self.shape.score_confidence()

        # TODO sigmoid works quite well but it can mess with the reflect score due to precision errors
        # TODO add a real fix
        if shape_conf <= 0.00000001:
            return reflect

        return self.sigmoid(reflect) * reflect_conf + self.sigmoid(shape) * shape_conf * self.shape_w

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