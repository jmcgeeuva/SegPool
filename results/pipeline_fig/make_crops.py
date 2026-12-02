"""Crop the poodle row of results/poster/assets/segpool_example.png into the pipeline figure's panels.

    ~/.conda/envs/bound/bin/python results/pipeline_fig/make_crops.py
"""
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "poster" / "assets" / "segpool_example.png"
im = Image.open(SRC).convert("RGB")
s = im.size[0] / 2576                     # boxes measured on a 2576-px-wide preview
y0, y1 = 57, 470
boxes = {"image": (15, 428), "sam2": (532, 945), "masked": (1049, 1462),
         "loss": (1550, 1952), "target": (2067, 2469)}
for name, (x0, x1) in boxes.items():
    yy0, yy1 = (62, 466) if name in ("loss", "target") else (y0, y1)
    box = tuple(int(round(v * s)) for v in (x0, yy0, x1, yy1))
    box = (box[0] + 4, box[1] + 4, box[2] - 4, box[3] - 4)   # drop the axes frame
    im.crop(box).save(HERE / "assets" / f"{name}.png")
    print(name, box)
