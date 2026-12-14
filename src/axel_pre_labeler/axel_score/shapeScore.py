from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import make_smoothing_spline

from axel_pre_labeler.axel_score.scoreBase import ScoreBase

if TYPE_CHECKING:
    from axel_pre_labeler import LableCore


class ShapeScore(ScoreBase):
    # Wheels touch the ground: the lower outline of the vehicle comes down to the ground there.
    # A circle scores by how well its bottom (cx, cy - radius) sits on such a contact, inside a band around the ground
    # (tires sag, the leveled ground isn't exactly at 0). On its own it can't pick a radius or a height in that band.

    def __init__(self, lableCore: 'LableCore'):
        self.bin_width = 0.05       # m along x, the lowest point of every bin forms the lower outline
        self.smoothing = 1e-4       # lam of the smoothing spline, higher = smoother curve
        self.ground_level = 0.0     # the transform levels the ground to y = 0
        self.ground_band = 0.08     # points lower than this above the ground can be ground
        self.ground_gap = 0.06      # ... if nothing is within this distance above them in their bin
        self.contact_height = 0.1   # curve below ground + this = wheel touches the ground
        self.merge_gap = 0.3        # low patches closer than this belong to the same wheel
        self.flank = 0.5            # how far to look for the tire flanks next to a patch
        self.slope_min = 0.5        # a wheel needs a slope at least this steep on both sides
        self.pos_sigma = 0.1        # m, score drop when cx misses a contact
        self.bottom_min = -0.079    # m, lowest circle bottom (cy - r) that still scores fully (q25 Pkw of accepted labels)
        self.bottom_max = 0.0       # m, highest circle bottom that scores fully
        self.height_sigma = 0.03    # m, score drop once the circle bottom leaves [bottom_min, bottom_max]

        self.curve_x = np.empty(0)
        self.curve_y = np.empty(0)
        self.contacts = np.empty(0)
        self.ground_share = 0.0

        self.debug: list[str] = []
        super().__init__(lableCore)

    def post_load_Calc(self):
        x, y = self.LableCore.x, self.LableCore.y

        # Bins along x (no reliance on discrete scan lines), sorted so the lowest point of a bin comes first
        b = np.floor((x - x.min()) / self.bin_width).astype(int)
        order = np.lexsort((y, b))
        x, y, b = x[order], y[order], b[order]
        first = np.r_[True, b[1:] != b[:-1]]

        # Ground left over from the transform: low points with an empty gap above them in their bin.
        # Filtering them would also drop tire bottoms (dark rubber has gaps too), so they only lower the confidence
        gap = np.r_[np.where(first[1:], np.inf, y[1:] - y[:-1]), np.inf]
        ground = (y < self.ground_level + self.ground_band) & (gap > self.ground_gap)
        self.ground_share = len(np.unique(b[ground])) / first.sum()

        # Curve from below the car along the lowest points, and its slope
        spline = make_smoothing_spline(x[first], y[first], lam=self.smoothing)
        self.curve_x = np.arange(x[first][0], x[first][-1], 0.01)
        self.curve_y = spline(self.curve_x)
        slope = spline.derivative()(self.curve_x)

        # Height change: patches where the curve comes down to the ground
        low = np.diff((self.curve_y <= self.ground_level + self.contact_height).astype(int), prepend=0, append=0)
        starts, ends = self.curve_x[low[:-1] == 1], self.curve_x[low[1:] == -1]
        # Noisy tire bottoms split one wheel into several patches, join them again
        split = np.flatnonzero(starts[1:] - ends[:-1] >= self.merge_gap)
        starts, ends = np.r_[starts[:1], starts[split + 1]], np.r_[ends[split], ends[-1:]]

        # Derivative: a wheel needs a steep descent before its patch and a steep rise after it
        cx = self.curve_x
        self.contacts = np.array([(a + e) / 2 for a, e in zip(starts, ends)
                                  if slope[(cx >= a - self.flank) & (cx <= a)].min(initial=0) <= -self.slope_min
                                  and slope[(cx >= e) & (cx <= e + self.flank)].max(initial=0) >= self.slope_min])
        self.debug = [f"ground contacts: {np.round(self.contacts, 2)}; ground share: {self.ground_share:.2f}"]

    def scores(self, cxs: list[int | float], cy, radius: np.float64):
        # Distance of the circle bottom to the nearest contact, 0 everywhere if there is none
        dx = np.abs(np.asarray(cxs)[:, None] - self.contacts[None, :]).min(axis=1, initial=np.inf)
        dy = cy - radius - self.ground_level
        dy = dy - np.clip(dy, self.bottom_min, self.bottom_max)  # distance outside the band, 0 inside
        return np.exp(-0.5 * (dx / self.pos_sigma) ** 2 - 0.5 * (dy / self.height_sigma) ** 2)

    def get_tune_parameters(self) -> list[tuple[object, str, float, float, float, float]]:
        return [(self, "pos_sigma", 0.01, 2, 2, 0.01), (self, "height_sigma", 0.005, 1, 3, 0.005),
                (self, "bottom_min", -0.3, 0.0, 3, 0.005), (self, "bottom_max", -0.3, 0.1, 3, 0.005)]

    def score_confidence(self) -> float:
        # Found as many contacts as there are axles, and no ground in the way of the lower outline
        found, expected = len(self.contacts), self.LableCore.axel_data.count
        return min(found, expected) / max(found, expected, 1) * (1 - self.ground_share)

    def draw(self, ax):
        ax.plot(self.curve_x, self.curve_y, color="red", label="lower curve")
        ax.scatter(self.contacts, np.full(len(self.contacts), self.ground_level), color="red", marker="^", s=80,
                   label=f"ground contacts (ground share {self.ground_share:.2f})")

    def debug_info(self) -> list[str]:
        return self.debug + [f"{type(self).__name__} Confidence: {self.score_confidence():.2f}"]