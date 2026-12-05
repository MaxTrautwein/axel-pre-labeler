import numpy as np

from axel_pre_labeler.Model import ModelStatistics
from axel_pre_labeler.axel_score.scoreBase import ScoreBase
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from axel_pre_labeler import LableCore

class DensityScore(ScoreBase):

    def score_confidence(self) -> float:
        # I have no idea how i would score thet here
        return 1

    def draw(self, ax):
        pass

    def _count_within(self, cxs: list[int], cy, rad: np.float64, strict: bool):
        # Number of points within rad of (cx, cy), for every cx in cxs at once.
        # A point is within rad exactly when x - h < cx < x + h, with h = sqrt(rad^2 - (y - cy)^2),
        # so sorting these interval ends once replaces a pass over all points per cx.
        h2 = rad ** 2 - (self.LableCore.y - cy) ** 2
        near = h2 > 0
        h = np.sqrt(h2[near])
        lo = np.sort(self.LableCore.x[near] - h)
        hi = np.sort(self.LableCore.x[near] + h)
        if strict:  # dist < rad
            return np.searchsorted(lo, cxs, "left") - np.searchsorted(hi, cxs, "right")
        return np.searchsorted(lo, cxs, "right") - np.searchsorted(hi, cxs, "left")  # dist <= rad


    def scores(self, cxs: list[int | float], cy, radius: np.float64):
        inside = self._count_within(cxs, cy, radius, strict=True)
        inner = inside - self._count_within(cxs, cy, radius - self.thickness, strict=True)
        outer = self._count_within(cxs, cy, radius + self.thickness, strict=False) - inside

        return self.score_circle(inside, inner, outer, radius, cxs)

    def __init__(self, lableCore: 'LableCore'):
        self.contrast_weight = 1.0 # higher = edge contrast counts more
        self.thickness = 0.08

        self.statistics: ModelStatistics = ModelStatistics(0, np.zeros(2), np.zeros(2))
        self.debug: list[str] = []
        super().__init__(lableCore)

    def get_tune_parameters(self) -> list[tuple[object, str, float, float, float, float]]:
        return [(self, "contrast_weight", 0, 100, 2, 0.1), (self, "thickness", 0.01, 1, 3, 0.01)]

    def score_circle(self, inside, inner, outer, radius: np.float64, cx):
        # Edge contrast: ring just inside the radius vs ring just outside it, all in points/m²
        t = self.thickness
        cDensity = inside / (np.pi * radius ** 2)
        innerDensity = inner / (np.pi * (radius ** 2 - (radius - t) ** 2))
        outerDensity = outer / (np.pi * ((radius + t) ** 2 - radius ** 2))

        return ((cDensity - self._background_density(cx, radius))
                + self.contrast_weight * (-outerDensity))

        return -outerDensity
        return ((cDensity - self._background_density(cx, radius))
                + self.contrast_weight * (innerDensity - outerDensity))

    def _background_density(self, cx, radius: np.float64):
        # Average density of all bins the circle touches
        edges, cum = self.statistics.binEdges, self.statistics.binDensityCum
        last_bin = len(edges) - 2
        first = np.clip(np.searchsorted(edges, cx - radius, "right") - 1, 0, last_bin)
        last = np.clip(np.searchsorted(edges, cx + radius, "right") - 1, 0, last_bin)
        return (cum[last + 1] - cum[first]) / (last - first + 1)

    def post_load_Calc(self):
        searchHeight = self.LableCore.cy_max + self.LableCore.radius_max
        in_space = self.LableCore.y <= searchHeight
        count = in_space.sum()

        # Less Bins seem better then more
        n_bins = int(np.ptp(self.LableCore.x) / (4 * self.LableCore.radius_max))
        counts, edges = np.histogram(self.LableCore.x[in_space], bins=n_bins,
                                     range=(self.LableCore.x.min(), self.LableCore.x.max()))
        density = counts / ((edges[1] - edges[0]) * searchHeight)

        self.debug = [f"count: {count}; density per bin: {np.round(density, 1)} points/m²"]
        self.statistics = ModelStatistics(count, edges, np.concatenate(([0], np.cumsum(density))))

    def debug_info(self) -> list[str]:
        return self.debug + [f"{type(self).__name__} Confidence: {self.score_confidence():.2f}"]