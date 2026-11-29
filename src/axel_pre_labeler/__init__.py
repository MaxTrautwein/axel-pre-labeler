import os
import argparse
from itertools import islice

from axel_pre_labeler.Config import Config
from axel_pre_labeler.LableCore import LableCore
from axel_pre_labeler.Model import PcdFile
from axel_pre_labeler.exporter import DataExporter
from axel_pre_labeler.gui import RunGui


def first_n_files(path, n: int | None =50):
    with os.scandir(path) as it:
        files = (e.path for e in it if e.is_file() and e.name.endswith(".pcd"))
        return list(islice(files, n))

def main() -> None:
    parser = argparse.ArgumentParser(
        prog='Labeler',
        description='Label Axels')
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()

    conf = Config.load()
    if conf is None:
        return

    count = conf.input.count
    if count == -1:
        count = None

    files = first_n_files(conf.input.path, count)

    exp = DataExporter(conf.output.path)

    Label_Core = LableCore(exp)

    if args.export:
        for file in files:
            Label_Core.load_file(PcdFile.from_path(file))
            Label_Core.export()
    else:
        Label_Core.load_file(PcdFile.from_path(files[0]))

        RunGui(Label_Core, files)