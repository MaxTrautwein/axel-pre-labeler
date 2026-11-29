from itertools import product

import numpy as np
from pypcd4 import PointCloud

from axel_pre_labeler.axel_score.densityScore import DensityScore
from axel_pre_labeler.axel_score.reflectScore import ReflectScore
from axel_pre_labeler.axel_score.scoreBase import ScoreBase
from axel_pre_labeler.axel_score.shapeScore import ShapeScore
from axel_pre_labeler.exporter import DataExporter
from axel_pre_labeler.Model import AxelMatch, AxelData, ModelStatistics, PcdFile

class LableCore:
    def __init__(self, exporter ):
        # TODO maybe add a uppper limit for the wheel
        # TODO maybe limit points exieeding a certian depth
        # TODO maybe tune the scoring with the point count
        self.DEBUG = False
        self.x: np.ndarray = []
        self.y: np.ndarray = []
        self.reflectivity: np.ndarray = []
        self.cy_min = 0.13
        self.cy_max = 0.5
        self.cy = 0.25
        self.cy_tol_step = 0.01
        self.radius = 0.34 # 0.3
        self.radius_min = 0.3
        self.radius_max = 0.67
        self.radius_step = 0.01
        #self.thickness_fact =0.1
        self.thickness = 0.08
        self.liftAxels_conf_gate = 30

        self.axel_data: AxelData | None = AxelData([],0,"")
        self.start_offset = -self.radius

        self.axels: list[AxelMatch] = []
        self.liftAxels: list[AxelMatch] = []

        self.exporter: DataExporter = exporter
        self.LoadedCorrectly: bool = True

        # TODO DensityScore needs a rework that now totally sucks
        #self.score: ScoreBase = DensityScore(self)

        #self.score: ScoreBase = ReflectScore(self)

        # If connfident Very good A Finding the X Offste
        # Suprisingly the Size seems alright morst of the times.
        self.score: ScoreBase = ShapeScore(self)



    def load_file(self, pcd_file: PcdFile) -> None:
        self.axels.clear()
        self.liftAxels.clear()
        self.LoadedCorrectly = True
        cloud = PointCloud.from_path(pcd_file.path)
        c_array = cloud.numpy()
        self.pcd_file = pcd_file
        self.x = c_array[:, 0]
        self.y = c_array[:, 2]
        self.reflectivity = c_array[:, 3]
        vehicle_id = pcd_file.vehicle_id
        print(vehicle_id)

        self.axel_data = AxelData.from_transform_json(pcd_file.transform_json)
        if self.axel_data is None:
            print(f"No data found for vehicle {vehicle_id}")
            self.LoadedCorrectly = False
        elif sum(self.axel_data.spacing_in_meters()) >= np.ptp(self.x):
            # Axles span more than the scanned vehicle (truncated scan or wrong match): no offset fits
            print(f"Axle spacing longer than the point cloud for vehicle {vehicle_id}")
            self.LoadedCorrectly = False
        else:
            self.score.post_load_Calc()
            conf = self.score.score_confidence()
            print(f"Confidence: {conf}")
            self.find_best_offset()
            self.find_axels()

        if self.DEBUG:
            # Effectivly disabled for not as its not working as intended
            self.find_lift_axels()

    def export(self) -> None:
        self.exporter.export(self.pcd_file, self.axels, self.liftAxels, self.axel_data,
                             {"cy": float(self.cy), "radius": float(self.radius),
                              "offset": float(self.start_offset)})

    def find_lift_axels(self):
        # Lifted wheels: above the regular cy, radius within 20% of the regular one, no overlap with any wheel
        self.liftAxels.clear()
        radii = np.arange(0.8 * self.radius, 1.2 * self.radius, self.radius_step)
        cys = np.arange(self.cy + self.cy_tol_step, self.cy + self.radius, self.cy_tol_step)
        cxs = np.arange(self.x.min(), self.x.max(), 0.01)

        # Candidates as rows of (score, cx, cy, radius)
        found = []
        for r, cy in product(radii, cys):
            score = self.score.scores(cxs, cy, np.float64(r))
            ok = score >= self.liftAxels_conf_gate
            for a in self.axels:
                ok &= np.hypot(cxs - a.cx, cy - a.cy) >= r + a.radius
            n = ok.sum()
            found.append(np.column_stack((score[ok], cxs[ok], np.full(n, cy), np.full(n, r))))
        cand = np.concatenate(found)

        # Best first, each pick removes everything it overlaps
        for _ in range(self.axel_data.count - 1):
            if not len(cand):
                break
            _, cx, cy, r = cand[np.argmax(cand[:, 0])]
            border, inside = self.circle_helper(cx, cy, r)
            score = self.score.scores([cx], cy, np.float64(r)).sum()
            self.liftAxels.append(AxelMatch(score, cx, cy, r, border, inside))
            cand = cand[np.hypot(cand[:, 1] - cx, cand[:, 2] - cy) >= cand[:, 3] + r]


    def circle_helper(self, cx, cy, radius = None):
        if radius is None:
            radius = self.radius

        dist = np.hypot(self.x - cx, self.y - cy)
        thickness = self.thickness

        inside = dist < radius
        border = (dist >= radius) & (dist <= radius + thickness)  # outer ring
        inner = (inside & (dist >= radius - thickness)).sum()

        return border, inside

    def find_best_offset(self) -> None:
        cys = np.arange(self.cy_min, self.cy_max, self.cy_tol_step)
        radii = np.arange(self.radius_min, self.radius_max, self.radius_step)

        results = [self.best_offset_for(r, cy) for r, cy in product(radii, cys)
                   if round(cy - r, 6) <= 0]  # round: arange drift must not exclude cy == r

        _, self.cy, self.start_offset, self.radius = max(results, key=lambda t: t[0])

    def best_offset_for(self, r, cy):
        spacing = np.cumsum(self.axel_data.spacing_in_meters())
        max_offset = -(self.x.max() - (spacing[-1] + r))
        offsets = np.arange(max_offset, r, 0.01)

        # One row per offset, one column per axel (same layout as spacing_axels)
        cxs = self.x.max() + offsets[:, None] - spacing[None, :]
        total = self.score.scores(cxs.ravel(), cy, r).reshape(cxs.shape).sum(axis=1)

        best = int(np.argmax(total))  # first maximum wins
        return total[best], cy, offsets[best], r


    def find_axels(self):
        self.axels.clear()

        self.axels = self.spacing_axels(self.cy, self.start_offset, self.radius)


    def spacing_axels(self, cy, offset, radius) -> list[AxelMatch]:
        # First axel at x max (+ offset), each following one spacing further towards x min
        axels = []
        cx = self.x.max() + offset
        for s in self.axel_data.spacing_in_meters():
            cx -= s
            border, inside = self.circle_helper(cx, cy, radius)
            score = self.score.scores([cx], cy, np.float64(radius)).sum()

            axels.append(AxelMatch(score, cx, cy, radius, border, inside))
        return axels

    def best_axels(self, allow_overlap) -> list[AxelMatch]:
        # Best circles per cy level, return the level with the highest score sum
        return self.axels