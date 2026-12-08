import hashlib
import json
import os
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

from axel_pre_labeler.Model import AxelMatch, AxelData, PcdFile


class DataExporter:
    """Writes <vehicle_id>.prelabel.json for axel-labler (format: ../axel-labler/docs/prelabel-format.md)."""

    def __init__(self, output_path: str):
        self.output_path = Path(output_path)
        self.version = subprocess.run(["git", "describe", "--always", "--dirty=+dirty"], cwd=Path(__file__).parent,
                                      capture_output=True, text=True).stdout.strip()

    def export(self, pcd_file: PcdFile, axels: list[AxelMatch], lift_axels: list[AxelMatch],
               axel_data: AxelData | None, tool_meta: dict) -> None:
        pcd = Path(pcd_file.path)
        doc = {
            "format": "axel-prelabel",
            "format_version": 1,
            "vehicle_id": pcd_file.vehicle_id,
            "pcd": {"file": pcd.name, "sha256": hashlib.sha256(pcd.read_bytes()).hexdigest()},
            "tool": {"name": "axel_pre_labeler", "version": self.version},
            "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ground_truth": None if axel_data is None else {
                "axle_space": axel_data.axle_space,
                "source": "mergeservice.public.weighing_data",
                "weighing_data_id": -1,
            },
            "axles": [self._axle(a, "axle") for a in axels] + [self._axle(a, "lift_axle") for a in lift_axels],
            "tool_meta": tool_meta,
        }

        target = self.target_path(pcd_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.tmp-{uuid.uuid4().hex}"
        tmp.write_text(json.dumps(doc, indent=2))
        os.replace(tmp, target)

    def target_path(self, pcd_file: PcdFile) -> Path:
        path = self.output_path / pcd_file.vehicle_id if pcd_file.uses_sub_folder else self.output_path
        return path / f"{Path(pcd_file.path).stem}.prelabel.json"

    @staticmethod
    def _axle(axel: AxelMatch, axle_type: str) -> dict:
        # x_min/x_max left to the labeler's depth fit
        return {"type": axle_type, "y": float(axel.cx), "z": float(axel.cy), "radius": float(axel.radius),
                "x_min": None, "x_max": None, "score": float(axel.score)}
