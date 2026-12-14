"""Export the 100k STL-10 unlabeled images as PNGs in the layout HPM's ImageListFolder reads.

    python tools/export_stl10_png.py --out $SEGPOOL_DATA/stl10_png
    python tools/export_stl10_png.py --out <dir> --check 2000    # verify an existing export

Writes <out>/train/NNNNNN.png (96x96 RGB, index order of torchvision's STL10 'unlabeled' split)
and <out>/train.txt ("NNNNNN.png 0" per line). Index order is the order of the region cache built
by tools/precompute_regions.py --dataset stl10, which SegPool relies on: image i of the
list must be image i of the cache. Reads STL-10 from $SEGPOOL_DATA/stl10 (see
`python tools/download_datasets.py stl10`).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from segpool.paths import DATA_ROOT  # noqa: E402
from torchvision import datasets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "stl10_png")
    ap.add_argument("--root", type=Path, default=DATA_ROOT / "stl10")
    ap.add_argument("--check", type=int, default=0,
                    help="verify an existing export on this many evenly spaced images instead of writing")
    args = ap.parse_args()
    ds = datasets.STL10(str(args.root), split="unlabeled", download=False)
    n = len(ds)                                   # 100000
    if args.check:
        lines = (args.out / "train.txt").read_text().splitlines()
        assert lines == [f"{i:06d}.png 0" for i in range(n)], "train.txt differs from the expected list"
        for i in np.linspace(0, n - 1, args.check).astype(int):
            a = np.asarray(Image.open(args.out / "train" / f"{i:06d}.png").convert("RGB"))
            assert np.array_equal(a, np.asarray(ds[i][0])), f"image {i} differs"
        print(f"export at {args.out} matches STL-10 unlabeled ({args.check} images checked, train.txt exact)")
        return
    (args.out / "train").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        ds[i][0].save(args.out / "train" / f"{i:06d}.png")
    (args.out / "train.txt").write_text("".join(f"{i:06d}.png 0\n" for i in range(n)))
    print(f"wrote {n} images to {args.out}")


if __name__ == "__main__":
    main()
