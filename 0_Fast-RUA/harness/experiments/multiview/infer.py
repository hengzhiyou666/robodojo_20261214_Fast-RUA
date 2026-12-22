"""Generate cached relative depth observations, independent from labels and geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .capture import load_rgb, save
from .da3 import DepthEngine

# Indices select views in (head, left_wrist, right_wrist) order.
MODES = {"single": (0, 1, 2), "head_right": (0, 2), "wrists": (1, 2), "joint": (0, 1, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    import torch
    cv2.setNumThreads(1)
    torch.manual_seed(2067)
    np.random.seed(2067)
    begin = perf_counter()
    model = DepthEngine()
    torch.cuda.synchronize()
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                  startup_s=perf_counter() - begin, modes=MODES, rows=[])
    for n, row in enumerate(json.loads((root / "manifest.json").read_text())):
        folder = root / "scenes" / row["name"]
        cams, rgb = load_rgb(folder)
        data, times = {}, {}
        for mode, indices in MODES.items():
            start = perf_counter()
            data[mode] = model.predict([rgb[i] for i in indices], [cams[i] for i in indices], joint=mode != "single")
            torch.cuda.synchronize()
            times[mode] = (perf_counter() - start) * 1000
            if not np.isfinite(data[mode]).any(axis=(1, 2)).all():
                raise ValueError(f"No valid depth for {folder.name}/{mode}")
        np.savez(folder / "depth.npz", **data)
        report["rows"].append(dict(name=folder.name, ms=times))
        if n % 8 == 0:
            print(n+1, folder.name, times, flush=True)
    report.update(peak_MiB=torch.cuda.max_memory_allocated()/2**20, elapsed_s=perf_counter() - begin)
    save(root / "inference.json", report)
    print("Completed", len(report["rows"]), "scenes", report["elapsed_s"], "s")


if __name__ == "__main__":
    main()
