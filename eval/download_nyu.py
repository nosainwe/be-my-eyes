# Copyright (c) 2026 Nosa Peter Inwe. AI and Innovation Workshop, UPEC (Prof. Masoud Navidi).
# Licensed under the GNU Affero General Public License v3.0. See LICENSE.

"""I fetch N images of NYU Depth v2 (official test split) with their measured depth, to check my depth model
against real 3D data instead of only against a second model.

NYU Depth v2 (Silberman et al., ECCV 2012) was recorded with a Microsoft Kinect: an RGB camera plus an infrared
projector and camera. The Kinect gets depth by triangulation, the same Z = f·B/d calculation as stereo, so each
pixel has a measured distance in metres. I use the Hugging Face copy (sayakpaul/nyu_depth_v2) and STREAM the
1 GB shard, keeping only the first N files, so I never download more than I need.

    python -m eval.download_nyu --n 50
"""
from __future__ import annotations

import argparse
import io
import os
import tarfile
import urllib.request

import h5py
import numpy as np
from huggingface_hub import hf_hub_url
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--every", type=int, default=6, help="keep one file in every k, so I get different rooms")
    ap.add_argument("--out", default="data/nyu_val_subset")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    url = hf_hub_url("sayakpaul/nyu_depth_v2", "data/val-000000.tar", repo_type="dataset")
    kept = seen = 0
    # urlopen gives me a file-like response, so tarfile can read the shard as it streams in ("r|" mode)
    with urllib.request.urlopen(url, timeout=120) as r:
        with tarfile.open(fileobj=r, mode="r|") as tf:
            for m in tf:
                if not m.name.endswith(".h5"):
                    continue
                seen += 1
                if (seen - 1) % a.every:
                    continue
                with h5py.File(io.BytesIO(tf.extractfile(m).read()), "r") as h:
                    rgb = np.transpose(np.asarray(h["rgb"]), (1, 2, 0))  # stored as 3xHxW
                    depth = np.asarray(h["depth"]).astype(np.float32)  # metres, 480x640
                stem = os.path.splitext(os.path.basename(m.name))[0]
                Image.fromarray(rgb).save(f"{a.out}/{stem}.jpg", quality=95)
                np.save(f"{a.out}/{stem}_depth.npy", depth)
                kept += 1
                print(f"{kept}/{a.n} {stem}  depth {depth.min():.2f}-{depth.max():.2f} m")
                if kept >= a.n:
                    break
    print("saved to", a.out)


if __name__ == "__main__":
    main()
