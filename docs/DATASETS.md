# Datasets

Run everything from the repository root in the `segpool-eval` environment, after `source paths.sh`.

| Variable | Holds | Default |
|---|---|---|
| `SEGPOOL_DATA` | datasets | `storage/datasets` |
| `SEGPOOL_REGIONS` | region maps | `storage/regions` |
| `SEGPOOL_RUNS` | checkpoints and results | `runs` |

Set them in the environment or in a file `paths.local.sh` (ignored by git), which `paths.sh` reads.

## 1. Download

| Dataset | Use | Images | Source |
|---|---|---|---|
| STL-10 | pre-training, `unlabeled` split only | 100,000 | [Stanford](https://cs.stanford.edu/~acoates/stl10/) |
| CIFAR-10, CIFAR-100 | transfer: official train / test splits | 50,000 / 10,000 each | [Toronto](https://www.cs.toronto.edu/~kriz/cifar.html) |
| Flowers-102 | transfer: fit on train + val, report on test | 2,040 / 6,149 | [Oxford](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) |

torchvision downloads all of them from their public sources; we do not redistribute any. Use a machine with internet access (on a cluster, usually the login node):

```bash
python tools/download_datasets.py stl10 cifar10 cifar100 flowers102
python tools/download_datasets.py --list           # what is there
```

## 2. Export STL-10 for HPM's loader

HPM reads an image folder and a list file. This writes the unlabeled images as 96×96 PNGs, in the order the region maps use:

```bash
python tools/export_stl10_png.py
python tools/export_stl10_png.py --check 2000      # compares 2,000 exported images with the original
```

## 3. Compute the region maps

Needed by SegPool and by the random-region control; not by MAE, HPM or the block control. SAM 2.1 (base, weights downloaded by Ultralytics on first use) takes about 6.4 s per image, or 180 GPU-hours in total. The work is split into chunks, so it can be interrupted and spread over GPUs:

```bash
sbatch scripts/slurm/precompute_regions.sbatch     # 4 GPUs; submit again if it hits the time limit
```

Without Slurm, on one GPU:

```bash
python tools/precompute_regions.py --prepare       # once
python tools/precompute_regions.py                 # or one process per GPU: --num-workers 4 --worker 0..3
python tools/precompute_regions.py --verify
```

For the SLIC ablation, add `--backbone slic --slic-region-patches 30` to each command. It needs no GPU.

`--verify` must report `images done 100,000 / 100,000`, no missing chunks and no problems.

## Expected layout

```
$SEGPOOL_DATA/
├── stl10/stl10_binary/
├── stl10_png/{train/000000.png ... 099999.png, train.txt}
├── cifar10/cifar-10-batches-py/
├── cifar100/cifar-100-python/
└── flowers102/flowers-102/
$SEGPOOL_REGIONS/stl10/
├── pretrain_sam2_224/{meta.json, rows_*.npy, rows_*.shapes.npy}    9.4 GB
└── pretrain_slic_224/                                              9.4 GB, SLIC ablation only
```
