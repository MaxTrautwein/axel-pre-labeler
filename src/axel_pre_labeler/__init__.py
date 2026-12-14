import os

# One BLAS/OpenMP thread per process: parallelism comes from the export workers, and per-worker
# thread pools (numpy and scipy each ship OpenBLAS) would oversubscribe the cores. Must run before numpy loads.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

from axel_pre_labeler.Config import Config
from axel_pre_labeler.LableCore import LableCore
from axel_pre_labeler.Model import PcdFile
from axel_pre_labeler.axel_score.densityScore import DensityScore
from axel_pre_labeler.axel_score.scoreBase import ScoreBase
from axel_pre_labeler.exporter import DataExporter


def first_n_files(path, n: int | None =50):
    with os.scandir(path) as it:
        files = (e.path for e in it if e.is_file() and e.name.endswith(".pcd"))
        return list(islice(files, n))

def first_n_CustomFusions(path, n: int | None =50):
    with os.scandir(path) as it:
        files = (sf.path + "/selected_frames.pcd" for sf in it if sf.is_dir())
        return list(islice(files, n))

def export_file(exp: DataExporter, path: str, score_cls: type[ScoreBase] | None = None) -> None:
    # Runs in a worker process; fresh LableCore per file since it keeps per-file state
    core = LableCore(exp)
    if score_cls is not None:
        core.score = score_cls(core)
    core.load_file(PcdFile.from_path(path))
    core.export()

def main() -> None:
    parser = argparse.ArgumentParser(
        prog='Labeler',
        description='Label Axels')
    parser.add_argument('--export', action='store_true')
    # sched_getaffinity, not cpu_count: on SLURM only the allocated cores, not the whole node
    parser.add_argument('-j', '--jobs', type=int, default=len(os.sched_getaffinity(0)),
                        help='worker processes for --export (default: cores available to this process)')
    parser.add_argument('--skip-done', action='store_true',
                        help='with --export: skip files whose prelabel.json already exists')
    args = parser.parse_args()

    conf = Config.load()
    if conf is None:
        return

    count = conf.input.count
    if count == -1:
        count = None

    exp = DataExporter(conf.output.path)

    if args.export:
        jobs = [(f, None) for f in first_n_files(conf.input.path, count)]
        # CustomFusions
        jobs += [(f, DensityScore) for f in first_n_CustomFusions(conf.input.path, count)]
        if args.skip_done:
            # Exports are written atomically, so an existing target is a finished one
            jobs = [(f, s) for f, s in jobs if not exp.target_path(PcdFile.from_path(f)).exists()]
        print(f"{len(jobs)} files to export with {args.jobs} workers", flush=True)
        with ProcessPoolExecutor(args.jobs) as pool:
            futures = [pool.submit(export_file, exp, f, score) for f, score in jobs]
            for fut in futures:
                fut.result()  # re-raises a worker's exception here

    else:
        # GUI Run
        from axel_pre_labeler.gui import RunGui

        Label_Core = LableCore(exp)
        files = first_n_files(conf.input.path, count)
        # files = first_n_CustomFusions(conf.input.path, count)

        Label_Core.load_file(PcdFile.from_path(files[0]))

        RunGui(Label_Core, files, 10)
