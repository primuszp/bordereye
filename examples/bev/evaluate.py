"""Evaluate explicitly supplied BEV weights on the configured dataset."""

import sys

from bordereye.ml.bev.workflow import run

if __name__ == "__main__":
    run("evaluate", sys.argv[1:])
