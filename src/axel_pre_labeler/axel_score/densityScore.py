import numpy as np
from matplotlib import patches

from axel_pre_labeler.axel_score.scoreBase import ScoreBase
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from axel_pre_labeler import LableCore

class DensityScore(ScoreBase):
    # Wheel arch: the scan lines of the body stop short of the tire, leaving a ring with (almost) no points
    # between the tire (just inside the radius) and the body (just outside it).
    # A circle scores by how empty its gap ring is compared to the sparser of the two bands next to it.

    def score_confidence(self) -> float:
        # I have no idea how i would score thet here
        return 1

    def _band_edges(self, radius):
        # Radii from inside out: tire band | gap ring at the radius | body band
        g, f = self.gap_width / 2, self.thickness
        return np.maximum([radius - g - f, radius - g, radius + g, radius + g + f], 0)

    def draw(self, ax):
        # Upper half of the band edges of every found axle: dashed = gap ring, dotted = outer edge of the flanks
        for a in self.LableCore.axels:
            for e, ls in zip(self._band_edges(a.radius), [":", "--", "--", ":"]):
                ax.add_patch(patches.Arc((a.cx, a.cy), 2 * e, 2 * e, theta1=0, theta2=180,
                                         color="orange", lw=0.8, ls=ls))

    def _count_within(self, cxs: list[int | float], cy, rad: np.float64):
        # Number of points with dist < rad of (cx, cy) in the upper half (y >= cy), for every cx in cxs at once.
        # Only the upper half: the arch gap exists above the axle, the sides show none and below it is ground.
        # A point is within rad exactly when x - h < cx < x + h, with h = sqrt(rad^2 - (y - cy)^2),
        # so sorting these interval ends once replaces a pass over all points per cx.
        rad = max(rad, 0)  # a negative radius would square to a positive one
        h2 = rad ** 2 - (self.LableCore.y - cy) ** 2
        near = (h2 > 0) & (self.LableCore.y >= cy)
        h = np.sqrt(h2[near])
        lo = np.sort(self.LableCore.x[near] - h)
        hi = np.sort(self.LableCore.x[near] + h)
        return np.searchsorted(lo, cxs, "left") - np.searchsorted(hi, cxs, "right")

    def scores(self, cxs: list[int | float], cy, radius: np.float64):
        # Bands from inside out: tire | gap ring at the radius | body, each as a half annulus, in points/m²
        edges = self._band_edges(radius)
        counts = np.array([self._count_within(cxs, cy, e) for e in edges])
        areas = np.maximum(np.pi / 2 * np.diff(edges ** 2), 1e-9)  # bands clamped away at a tiny radius
        inner, gap, outer = np.diff(counts, axis=0) / areas[:, None]

        # Empty gap between two dense flanks scores high. min, not mean: both flanks have to be dense,
        # otherwise a step into a very dense band (e.g. the sill above the arch) passes as a gap.
        # Relative to the mean density, so ~1 = empty gap with average flanks, whatever the cloud's density
        return (np.minimum(inner, outer) - gap) / self.mean_density

    def __init__(self, lableCore: 'LableCore'):
        self.gap_width = 0.03  # m, width of the empty ring at the radius
        self.thickness = 0.06  # m, width of each band next to the gap (tire inside, body outside)

        self.mean_density = 1.0
        self.debug: list[str] = []
        super().__init__(lableCore)

    def get_tune_parameters(self) -> list[tuple[object, str, float, float, float, float]]:
        return [(self, "gap_width", 0.005, 0.2, 3, 0.005), (self, "thickness", 0.01, 0.5, 3, 0.01)]

    def post_load_Calc(self):
        searchHeight = self.LableCore.cy_max + self.LableCore.radius_max
        count = (self.LableCore.y <= searchHeight).sum()
        self.mean_density = max(count, 1) / (np.ptp(self.LableCore.x) * searchHeight)

        self.debug = [f"count: {count}; mean density: {self.mean_density:.1f} points/m²"]

    def debug_info(self) -> list[str]:
        return self.debug + [f"{type(self).__name__} Confidence: {self.score_confidence():.2f}"]
