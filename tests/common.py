"""测试共用：并行执行、限制每个进程的线程数。"""
from __future__ import annotations

import os
import sys

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import multiprocessing

SEEDS = (1, 2, 3)


def _initialise():
    import cv2
    cv2.setNumThreads(1)


def parallel(function, jobs):
    workers = max(1, min(12, (os.cpu_count() or 4) - 3))
    with multiprocessing.Pool(workers, _initialise) as pool:
        return pool.map(function, jobs, chunksize=2)


def utf8_output():
    sys.stdout.reconfigure(encoding="utf-8")
