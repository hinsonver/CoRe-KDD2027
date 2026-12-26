"""Recompute descriptive contrasts from the saved CoRe replies. No model calls."""
import argparse
import ast
import csv
import json
from pathlib import Path

import derived_cells
import derived_joint
import derived_support
from score_movies import BUNDLE_SHA, checked
from verify_hospital import Archive, frozen_parser, require


class Inputs:
    """Only read files listed in the pinned manifests. Movie rows come from the separate bundle."""
    def __init__(self, root, movies):
        self.movies = movies
        if movies is not None:
            self.hashes = json.loads(checked(movies / "BUNDLE.json", BUNDLE_SHA))["files"]
        if root is not None:
            self.ar = Archive(root)
            self.w = self.json("data/witnesses/cluster_statistics.json")
            src = self.ar.file("code/src/probe_clean.py")
            self.parse, _ = frozen_parser(src)
            self.fields = literal(src, "IDENTITY")

    def read(self, name, movie=False):
        if movie:
            return checked(self.movies / name, self.hashes[name])
        return self.ar.file(name).read_bytes()

    def json(self, name, movie=False):
        return json.loads(self.read(name, movie))

    def table(self, name, movie=False):
        import io
        data = self.read("data/final/" + name + ".csv", movie).decode("utf-8-sig")
        return list(csv.DictReader(io.StringIO(data, newline=""), strict=True))


def literal(path, name):
    tree = ast.parse(path.read_bytes())
    [obj] = [node.value for node in tree.body if isinstance(node, ast.Assign)
             and any(getattr(t, "id", None) == name for t in node.targets)]
    return ast.literal_eval(obj)


def run(archive, movies, only):
    readers = {"cells": derived_cells.run, "support": derived_support.run, "joint": derived_joint.run}
    require(archive or only == "joint", "Provide --archive for the CoRe checkout")
    require(movies or only == "support", "Provide --movies for the separate Movies archive")
    data = Inputs(archive, movies)
    if only in ("support", "all"):
        data.syllables = literal(data.ar.file("code/src/hospital_variants.py"), "SYL")
    return {k: fn(data) for k, fn in readers.items() if only in ("all", k)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, help="CoRe checkout containing MANIFEST.sha256")
    cli.add_argument("--movies", type=Path, help="extracted Movies archive containing BUNDLE.json")
    cli.add_argument("--only", choices=("cells", "support", "joint", "all"), default="all")
    args = cli.parse_args()
    try:
        result = run(args.archive, args.movies, args.only)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, IndexError, TypeError, csv.Error) as exc:
        cli.error(str(exc))
