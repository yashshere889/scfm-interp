from __future__ import annotations

import logging
import os
import sys


def get_logger(name: str = "scfm") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        job = os.environ.get("SLURM_JOB_ID")
        task = os.environ.get("SLURM_ARRAY_TASK_ID")
        tag = f"[{job}{'_' + task if task else ''}] " if job else ""
        h.setFormatter(logging.Formatter(f"%(asctime)s {tag}%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(h)
        logger.setLevel(os.environ.get("SCFM_LOGLEVEL", "INFO"))
        logger.propagate = False
    return logger
