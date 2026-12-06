import json
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class AxelMatch:
    score: float
    cx: float
    cy: float
    radius: float

@dataclass
class AxelData:
    spacing: list[float]
    count: int
    axle_space: str

    def spacing_in_meters(self) -> list[float]:
        return [self.spacing[i] * 0.01 for i in range(len(self.spacing))]

    @classmethod
    def from_transform_json(cls, transform_json: str) -> 'AxelData | None':
        try:
            with open(transform_json) as f:
                axle_space = json.load(f).get("axle_space")
        except FileNotFoundError:
            return None
        if axle_space is None:
            return None
        spacing = [float(x) for x in axle_space.split(";")]
        count = len(spacing)
        return cls(spacing, count, axle_space)

@dataclass
class ModelStatistics:
    pointsInSearchSpace: np.int64
    binEdges: np.ndarray  # x edges of the density bins
    binDensityCum: np.ndarray  # cumsum of the per-bin density, with a leading 0


@dataclass
class PcdFile:
    path: str
    vehicle_id: str
    transform_json: str
    uses_sub_folder: bool

    @classmethod
    def from_path(cls, path: str) -> 'PcdFile':
        splits = path.split("/")
        filename = splits[-1]
        parent_folder = splits[-2]
        uses_sub_folder = False
        if filename.startswith("frame_") or filename == "selected_frames.pcd":
            vehicle_id = parent_folder
            transform_json = "/".join(splits[:-1]) + "/transform.json"
            uses_sub_folder = True
        else:
            vehicle_id = filename.replace(".pcd","")
            transform_json = os.path.splitext(path)[0] + ".transform.json"
        return cls(path, vehicle_id, transform_json, uses_sub_folder)
