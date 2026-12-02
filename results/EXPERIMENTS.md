# Experiments: how to reproduce

Each experiment compares two pretraining arms:

* **random**: MAE with uniform random masking (the baseline)
* **curriculum**: segpool, which uses SAM2-segment-pooled hard-patch masking with an easy-to-hard ramp

Each arm is pretrained once per seed. The checkpoint is then evaluated with a
linear probe and kNN (frozen encoder), and with full fine-tuning.

Run every command from the repository root. Outputs go to
`/scratch/$USER/unimask_runs/segpool_pretrain/`, which the commands below call `$R`:

```bash
R=/scratch/$USER/unimask_runs/segpool_pretrain
```

---

## 1. Pretraining (Slurm)

`scripts/slurm/segpool_pretrain.sbatch` submits itself as a **chain of jobs**. Each
job ("link") resumes from `last.pt`, and Slurm runs the links one at a time. **Launch it
with `bash`, not `sbatch`.** Spare links exit immediately once the run is complete.

The run directory is `$R/<TAG>_<DATASET>_s<SEED>`.

### STL-10 (500 epochs, 1 GPU)

```bash
# curriculum: alpha 0 -> 0.5 over epochs 0-249, then held
TAG=curriculum500_fix SHRINKAGE=0.5 TIME_LIMIT=12:00:00 LINKS=6 \
  bash scripts/slurm/segpool_pretrain.sbatch

# random baseline
TAG=random500_fix MASK_SOURCE=random TIME_LIMIT=12:00:00 LINKS=6 \
  bash scripts/slurm/segpool_pretrain.sbatch
```

### ImageNet-1k (200 epochs, 4 GPUs)

The ImageNet runs are limited by data loading, so each link needs 48 CPUs. That
restricts them to A100 and A40 nodes.

```bash
# curriculum: alpha 0 -> 0.5 over epochs 0-99, then held; beta held at 0
TAG=in1k_curriculum200 DATASET=imagenet1k EPOCHS=200 SHRINKAGE=0.5 BETA_T=0 \
  GPUS=4 CPUS=48 MEM=192G CONSTRAINT="a100|a40" TIME_LIMIT=12:00:00 LINKS=8 \
  bash scripts/slurm/segpool_pretrain.sbatch

# random baseline
TAG=in1k_random200 DATASET=imagenet1k EPOCHS=200 MASK_SOURCE=random \
  GPUS=4 CPUS=48 MEM=192G CONSTRAINT="a100|a40" TIME_LIMIT=12:00:00 LINKS=8 \
  bash scripts/slurm/segpool_pretrain.sbatch
```

Each ImageNet arm took about 3 days of wall-clock time. If a chain runs out of links
before `summary.json` shows `"epochs_completed": 200`, rerun the same command with a
small `LINKS` value. It resumes from `last.pt`.

### Pretraining seeds

Set `SEED` (default `0`). Each seed gets its own run directory, for example `..._s1`:

```bash
SEED=1 TAG=random500_fix MASK_SOURCE=random TIME_LIMIT=12:00:00 LINKS=6 \
  bash scripts/slurm/segpool_pretrain.sbatch
```

Do not change any other setting when relaunching an existing `TAG`/`SEED`. The script
refuses to resume a run under different settings.

---

## 2. Linear probe + kNN (Slurm)

The script evaluates one checkpoint on CIFAR-10, CIFAR-100 and Flowers102, the tasks
listed in the run's config. It uses the run's own `config.json`.

```bash
# STL-10, final checkpoint (epoch 499)
for ARM in curriculum500_fix random500_fix; do
  sbatch scripts/slurm/eval.sbatch $R/${ARM}_stl10_s0/config.json \
    $R/${ARM}_stl10_s0/epoch0499.pt $R/evals/${ARM}_epoch0499
done

# ImageNet-1k, final checkpoint (epoch 199)
for ARM in in1k_curriculum200 in1k_random200; do
  sbatch scripts/slurm/eval.sbatch $R/${ARM}_imagenet1k_s0/config.json \
    $R/${ARM}_imagenet1k_s0/epoch0199.pt $R/evals/${ARM}_epoch0199
done
```

We ran the probe once per checkpoint, with seed 0 taken from the config.

---

## 3. Fine-tuning (Slurm)

```bash
sbatch --export=ALL --job-name=<name> scripts/slurm/finetune.sbatch \
  <config> <checkpoint> <out_dir> <dataset> --seed <N>
```

**Each job runs one dataset.** The `<dataset>` argument selects which one.

> **Note: switching between CIFAR and Flowers.** Change the `<dataset>` argument
> (`cifar10`, `cifar100` or `flowers102`). The dataset must also be listed under
> `finetune.datasets` in `<config>`:
>
> * **CIFAR-10 / CIFAR-100**: pass the run's own `config.json`. It already lists both,
>   with a recipe of 50 epochs, batch 128 and lr 1e-4.
> * **Flowers102**: pass `finetune_flowers102.yaml` instead. It inherits everything
>   from `config.json` and swaps in a Flowers recipe of 100 epochs, batch 64 and
>   lr 1e-4. Flowers has only 2,040 training images, so the CIFAR recipe would give
>   just 750 steps. Create the file once per run directory:
>
> ```bash
> RUN=$R/in1k_curriculum200_imagenet1k_s0   # repeat for each run directory
> cat > $RUN/finetune_flowers102.yaml <<EOF
> _base_: $RUN/config.json
> finetune:
>   datasets:
>     - {name: flowers102, img_size: 224, epochs: 100, batch_size: 64, lr: 1.0e-4}
> EOF
> ```

### Fine-tuning seeds

`--seed N` sets the fine-tuning seed. It does not select a different pretraining run.
We ran seeds 0, 1 and 2 and report mean ± std. The output directory ends in `_seed<N>`.

### STL-10 pretrained checkpoints (epoch 499)

```bash
# CIFAR-100, 3 seeds, both arms. Change DS=cifar10 for CIFAR-10.
DS=cifar100
for ARM in curriculum500_fix random500_fix; do
  RUN=$R/${ARM}_stl10_s0
  for S in 0 1 2; do
    sbatch --export=ALL --job-name=ft-${ARM}-e0499-${DS}-s$S scripts/slurm/finetune.sbatch \
      $RUN/config.json $RUN/epoch0499.pt $R/finetune/${ARM}_epoch0499_${DS}_seed$S $DS --seed $S
  done
done
```

The existing STL-10 seed-0 fine-tunes were saved without the `_seed0` suffix
(`$R/finetune/<arm>_epoch0499_<ds>`).

### ImageNet-1k pretrained checkpoints (epoch 199)

```bash
# CIFAR: change DS between cifar10 and cifar100
DS=cifar100
for ARM in in1k_curriculum200 in1k_random200; do
  RUN=$R/${ARM}_imagenet1k_s0
  for S in 0 1 2; do
    sbatch --export=ALL --job-name=ft-${ARM}-e0199-${DS}-s$S scripts/slurm/finetune.sbatch \
      $RUN/config.json $RUN/epoch0199.pt $R/finetune/${ARM}_epoch0199_${DS}_seed$S $DS --seed $S
  done
done

# Flowers102: dataset argument is flowers102 AND the config is finetune_flowers102.yaml
DS=flowers102
for ARM in in1k_curriculum200 in1k_random200; do
  RUN=$R/${ARM}_imagenet1k_s0
  for S in 0 1 2; do
    sbatch --export=ALL --job-name=ft-${ARM}-e0199-${DS}-s$S scripts/slurm/finetune.sbatch \
      $RUN/finetune_flowers102.yaml $RUN/epoch0199.pt $R/finetune/${ARM}_epoch0199_${DS}_seed$S $DS --seed $S
  done
done
```

Expected run time per job: CIFAR takes about 45 min on an A100 and about 1.5 h on an
A40. Flowers takes about 20 min.

---

## 4. Collecting results

```bash
python3 scripts/results_csv.py   # writes results/<pretrain>/{linear_probe,knn,finetune}.csv
```

Each CSV has the columns `dataset, random pp, curriculum pp, delta, random file path,
curr file path`. Fine-tune rows average whichever seeds exist on disk.

Check job status with `squeue -u $USER`. Logs are in `logs/<job-name>-<jobid>.out`.
