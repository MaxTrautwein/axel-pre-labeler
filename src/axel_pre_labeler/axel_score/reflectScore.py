from typing import TYPE_CHECKING

import numpy as np

from axel_pre_labeler.axel_score.scoreBase import ScoreBase

if TYPE_CHECKING:
    from axel_pre_labeler import LableCore

class ReflectScore(ScoreBase):

    def score_confidence(self):
        # The Reflection Score can Only work if there is a big enough of a difference between
        # Wheel and the rest of the car
        # TODO Seems to be overall to high for bad cars
        rel_val = np.median(self.LableCore.reflectivity)
        rel_val = np.clip(rel_val, 0, 200)
        conf = (1 - 9.0 ** (-rel_val / 100)) / (1 - 1 / 81)
        return conf

    def draw(self, ax):
        pass


    def __init__(self, lableCore: 'LableCore'):
        self.refl_threshold = 150.0  # below = rewarded, above = penalised
        self.high_penalty = 5.0      # weight of one high reflect point is -high_penalty
        self.debug: list[str] = []
        super().__init__(lableCore)

    def _weight(self, refl):
        # Maybe some more tuning
        return np.where(refl < self.refl_threshold, 1.0, -np.log2(refl))

    def _sum_within(self, cxs, cy, rad: np.float64):
        # Weighted version of DensityScore._count_within: sum of point weights with dist < rad, for every cx at once.
        # argsort keeps each weight attached to its interval end, and the prefix sum turns
        # a searchsorted position into "sum of all weights before it".
        h2 = rad ** 2 - (self.LableCore.y - cy) ** 2
        near = h2 > 0
        h = np.sqrt(h2[near])
        x = self.LableCore.x[near]
        w = self._weight(self.LableCore.reflectivity[near])

        lo_order = np.argsort(x - h)
        hi_order = np.argsort(x + h)
        lo_cum = np.concatenate(([0.0], np.cumsum(w[lo_order])))
        hi_cum = np.concatenate(([0.0], np.cumsum(w[hi_order])))

        return (lo_cum[np.searchsorted((x - h)[lo_order], cxs, "left")]
                - hi_cum[np.searchsorted((x + h)[hi_order], cxs, "right")])

    def scores(self, cxs: list[int | float], cy, radius: np.float64):
        # Per m², otherwise a bigger radius always collects more weight
        return self._sum_within(cxs, cy, radius) / (np.pi * radius ** 2)

    def post_load_Calc(self):
        pass

    def get_tune_parameters(self) -> list[tuple[object, str, float, float, float, float]]:
        return [(self, "refl_threshold", 0, 255, 0, 5), (self, "high_penalty", 0, 100, 1, 0.5)]

    def debug_info(self) -> list[str]:
        return self.debug + [f"{type(self).__name__} Confidence: {self.score_confidence():.2f}"]