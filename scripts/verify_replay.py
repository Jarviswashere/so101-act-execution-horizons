"""Compare newly computed windows to the archived 64k run."""

import argparse
import csv
from math import isclose
from pathlib import Path

from trials import ROOT


def read(path, step=None):
    result = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if step and r["step"] != step:
                continue
            k = (r["episode"], r["frame"])
            if k in result:
                raise ValueError(f"Duplicate start {k}")
            result[k] = r
    return result


def compare(path):
    expected = read(ROOT / "analysis/replay.csv", "64000")
    actual = read(path)
    if len(expected) != 240 or expected.keys() != actual.keys():
        raise ValueError("Need the same 240 windows")
    for key, row in expected.items():
        for field in [
            "cell",
            "reference_frame",
            "passed",
            "close_index",
            "error_mm",
            "error_s",
            "action_mae",
        ]:
            a, b = row[field], actual[key][field]
            if a != b and (
                field not in ("error_mm", "error_s", "action_mae")
                or not a
                or not b
                or not isclose(float(a), float(b), abs_tol=1e-3, rel_tol=1e-5)
            ):
                raise ValueError(f"{key} {field}: archived {a}, observed {b}")
    print("240 starts matched. Passing closures retained by execution cutoff:")
    for n in (80, 92, 100):
        passes = [int(r["close_index"]) for r in actual.values() if r["passed"] == "1"]
        print(n, sum(i + 3 <= n for i in passes), "/", len(passes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    compare(parser.parse_args().csv)
