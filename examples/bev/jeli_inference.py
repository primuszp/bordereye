"""Run explicitly supplied BEV weights on a Jeli-style LAS pair."""

from __future__ import annotations

import argparse

from bordereye.ml.bev.workflow import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--ground", required=True, help="ground-classified LAS/LAZ file")
    parser.add_argument("--off-ground", required=True, help="off-ground LAS/LAZ file")
    parser.add_argument("--out", default="output/bev/jeli_example")
    args, extra = parser.parse_known_args()

    run(
        "jeli",
        [
            "--weights", args.weights,
            "--ground", args.ground,
            "--off-ground", args.off_ground,
            "--out", args.out,
            "--output-prefix", "jeli_bev",
            *extra,
        ],
    )


if __name__ == "__main__":
    main()
