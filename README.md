# HistoPrompt-LoRA

Train DINOv3 ViT-S/16 on unlabeled Camelyon17 training patches, then measure whether its frozen features recognize tumor tissue at an unseen hospital. The combined model directly updates **all original weights in blocks 11 and 12**, including their attention, MLP, normalization and LayerScale parameters. Both blocks also receive a hospital-specific rank-8 LoRA update on query and value. Four shared prompts and up to four hospital prompts enter just before block 11.

## Set up one college GPU

Run the commands below from the checkout containing `histo/` and `requirements.txt`. If you have local edits, transfer the working tree itself. Cloning a branch transfers only committed, pushed files. For example, after substituting your account and assigned hostname, run this **on your Mac** from the project directory:

```bash
rsync -av -e 'ssh -p 130' --exclude='.git/' --exclude='.venv/' --exclude='__pycache__/' --exclude='runs/' ./ YOUR_USER@YOUR_SERVER:~/HistoPrompt-LoRA/
ssh -p 130 YOUR_USER@YOUR_SERVER
```

Use the lab's approved mass storage for the dataset, checkpoint and outputs. The pretrained weights on the Mac are in the sibling `Pretrained_Weights/` folder, outside this checkout. Copy that checkpoint separately if the lab does not already have it. Use the GPU assigned to you. Check availability with `nvidia-smi` and avoid GPU 0 on biglens per the lab instructions. These are foreground commands for one GPU. Run them inside your allocation if your cluster uses a scheduler.

On the cluster, use Python 3.11 or 3.12 and a CUDA-enabled PyTorch / torchvision pair compatible with the node's driver. A provided working lab environment is sufficient. For a lab Python with PyTorch already installed, create an environment as follows:

```bash
cd ~/HistoPrompt-LoRA
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
# For a fresh environment, install the matching CUDA torch/torchvision pair first.
python -m pip install -r requirements.txt
python -c 'import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

On a directly accessed lab server, set `CUDA_VISIBLE_DEVICES` to your allocated physical GPU before this check. Under a scheduler, use the visibility it supplies. The program uses the first visible GPU. Consult the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for driver-specific installation commands.

### Point the program at your inputs

Edit these example paths for your storage allocation. `WILDS_ROOT` is the **parent** of `camelyon17_v1.0/`. The dataset directory must contain the extracted WILDS release, including `metadata.csv`, its release marker and `patches/`. Check for the shared lab copy first. If needed, obtain the official [Camelyon17-WILDS data](https://wilds.stanford.edu/datasets/#camelyon17). `DINO_WEIGHTS` points to the original Meta ViT-S/16 LVD-1689M state dictionary.

```bash
export WILDS_ROOT=/your/mass/storage/datasets
export DINO_WEIGHTS=/your/mass/storage/weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
export DINO_REPO=/your/mass/storage/software/dinov3
export RUNS=/your/mass/storage/histoprompt-runs
mkdir -p "$RUNS"

# One-time setup if this DINOv3 checkout is not already available:
git clone https://github.com/facebookresearch/dinov3.git "$DINO_REPO"
git -C "$DINO_REPO" checkout 6876159a11b4df116f30f667f8c9888617df0751
```

Use a separate checkout for that revision if the lab copy is shared. The trainer loads code and weights from disk. Re-export the four paths and activate the environment in each new shell.

## Trigger the runs

**1. Inspect the data and smoke-test both training stages.** The grid shows the original source patch, two global crops and six local crops per row. Review the tissue detail and staining before allocating hours of GPU time. Use fresh output directories for new runs.

```bash
python -m histo.inspect_data --grid "$RUNS/crops.png"
python -m histo.train --variant combined --epochs 2 --limit 256 --batch 4 --accumulation 4 --out "$RUNS/smoke-ssl"
python -m histo.probe fit --encoder "$RUNS/smoke-ssl/encoder.pt" --mode transfer --limit 256 --epochs 2 --out "$RUNS/smoke-probe"
```

Look for a successful optimizer step, finite loss, an epoch completion record, an encoder export and a selected probe. Inspect GPU utilization and memory during the smoke run. Reduce the SSL microbatch for memory pressure. For the full run, `--batch 8 --accumulation 32` gives the same target effective batch of 256 as the defaults. Adjust `--workers` to fit allocated CPUs and storage throughput.

**2. Establish the pretrained baseline.** Fit a linear classifier on source features from the original checkpoint. The default global and downstream resolution is 128. To study native resolution, pass `--resolution 96` to this command and to each corresponding SSL run. Keep the resolution consistent for comparisons.

```bash
python -m histo.probe fit --mode stripped --out "$RUNS/pretrained-probe"
```

**3. Train the combined student and teacher.** This is the main self-supervised training command.

```bash
python -m histo.train --variant combined --epochs 20 --batch 16 --accumulation 16 --out "$RUNS/combined"
```

Every completed epoch atomically replaces `last.pt` with student, EMA teacher, both heads, optimizer, scaler, center and progress. To recover, repeat the **same command** with `--resume`, including the original worker count and all overrides. Work in an interrupted epoch is replayed. On completion, `encoder.pt` holds the final EMA adaptation parameters, source hospital mapping, configuration and input fingerprints. Keep the original base weights. `metrics.jsonl` contains setup, optimizer and resource measurements.

**4. Fit and validate the downstream classifiers.** Train a separate linear classifier for each feature definition. Use the same labeled source patches and probe settings for both.

```bash
python -m histo.probe fit --encoder "$RUNS/combined/encoder.pt" --mode transfer --out "$RUNS/transfer-probe"
python -m histo.probe fit --encoder "$RUNS/combined/encoder.pt" --mode stripped --out "$RUNS/stripped-probe"
```

`transfer` keeps the EMA shared prompts and adapted blocks. `stripped` uses the same adapted blocks with all prompts and LoRA disabled. Both apply the identical inference policy to source, ID validation, and OOD images. Each command fits a 384-to-2 linear classifier on cached-in-RAM source features. It records ID and OOD validation metrics each epoch, and saves the first epoch attaining the highest OOD validation accuracy to `probe.pt`. This artifact includes the classifier and its exact encoder adaptation. The probe uses AdamW, learning rate 0.001, zero weight decay, unweighted cross-entropy, batch size 256 and 20 epochs by default. Its `--batch` flag controls image feature extraction.

**5. Evaluate on the final unseen hospital.** After choosing preprocessing, training variants and probe settings on validation, run each predeclared comparison once. For the study below these are the pretrained baseline, the combined model with shared prompts and the assignment's stripped control.

```bash
python -m histo.probe test --probe "$RUNS/pretrained-probe/probe.pt" --out "$RUNS/test-pretrained"
python -m histo.probe test --probe "$RUNS/transfer-probe/probe.pt" --out "$RUNS/test-transfer"
python -m histo.probe test --probe "$RUNS/stripped-probe/probe.pt" --out "$RUNS/test-stripped"
```

Each result records accuracy and ROC-AUC on the official test split, the ID-validation minus OOD-test accuracy gap, and a hash of the probe. Accuracy and gap are fractions. Ten percentage points corresponds to 0.10.

## What happens in one SSL step

1. The loader reads source images and the official hospital IDs. The SSL dictionary contains the eight crops, hospital ID and sample index. It excludes the target and WILDS' duplicate label metadata.
2. Student and teacher receive the same two global views. The student also sees six local views. Each branch runs its images through the frozen patch embedding and blocks 1–10 with the checkpoint's patch-grid positions. We use deterministic backbone RoPE coordinates and sample view diversity in the data pipeline.
3. Before block 11, the encoder inserts four shared prompts and the selected hospital's four prompts between the register tokens and the patches. A 50% per-image dropout omits the hospital prompts across every view and both branches. Hospital LoRA stays active during that dropout.
4. In each of the last two blocks, query and value use the trainable common weight plus the selected hospital's low-rank update. Rank and alpha are both 8. Keys use the trainable common weight. Each update starts at zero. The normalized CLS output has 384 features.
5. The student matches the teacher's centered prototype distribution across 14 cross-view pairs. Each teacher global view predicts the other global view and six student local views. The temporary head uses a three-layer MLP, width 1024, a normalized 256-dimensional bottleneck and 8192 prototypes. Prototype directions are frozen for the first epoch.
6. AdamW updates both final blocks at peak learning rate 0.00003, prompts and LoRA at 0.001, and the projection head at 0.0005. The schedule warms up for two epochs and then decays with a cosine schedule. The trainer clips gradients to norm 3. CUDA runs use FP16 autocast and loss scaling. After successful steps it updates the EMA teacher (momentum 0.992 to 1) and the teacher center (momentum 0.9). Student temperature is 0.1 and teacher temperature warms from 0.04 to 0.07.

## Controlled comparisons

Each SSL variant directly trains blocks 11 and 12. Use a new run directory for each, then fit a probe with the matching encoder.

| Variant | Additional components during SSL | Transfer inference |
| --- | --- | --- |
| `backbone` | None | Adapted backbone |
| `shared` | Shared prompts | Adapted backbone and shared prompts |
| `prompts` | Shared and source-hospital prompts | Adapted backbone and shared prompts |
| `lora` | Hospital-specific Q/V LoRA | Adapted backbone |
| `combined` | Both prompt types and hospital Q/V LoRA | Adapted backbone and shared prompts |

For example, train `--variant prompts` and `--variant combined` with the same settings and compare their transfer probes to measure the incremental effect of including hospital LoRA during training. A separately trained `backbone` run measures ordinary last-two-block adaptation. Stripping a combined checkpoint measures what its backbone learned **while training with** prompts and LoRA. Use `probe fit --mode source` only for a known-hospital diagnostic. It trains on source and selects on `id_val`; its artifact is ineligible for OOD testing.

## File-by-file walkthrough

| File | What to read it for |
| --- | --- |
| `histo/settings.py` | The `Settings` dataclass is the record of one SSL experiment. It validates the training shape and resolution, and is serialized into checkpoints. `asset()` resolves the three external input paths. |
| `histo/data.py` | Opens Camelyon17 using WILDS' official split. `audit()` checks domain separation and unique patch paths, then fingerprints the metadata. `Patches.__getitem__()` has separate SSL and supervised outputs. The crop functions define the only stochastic image transforms. |
| `histo/inspect_data.py` | A data-only entry point. It prints hospital counts by split and writes an optional source-image grid. Run it before loading the backbone. |
| `histo/adapters.py` | `Prompts` owns the shared bank and per-hospital banks. `LowRank` maps down to rank 8 and back up. `QueryValueLoRA` constructs a Q/K/V-shaped weight update with a zero key slice, preserving the upstream fused projection. |
| `histo/model.py` | Loads Meta's local ViT-S/16 and the supplied checkpoint. `Encoder.forward()` runs the frozen prefix once per crop group. It groups examples by hospital and prompt presence, invokes `_tail()` on blocks 11–12, then restores sample order. `functional_call` substitutes the effective Q/V weight for that forward pass while preserving gradients to both the common weight and the adapter. |
| `histo/dino.py` | Contains only the projection head, the centered cross-view loss, and the EMA update. The loss function is where same-view pairs are excluded, and where the teacher target is detached. |
| `histo/train.py` | The SSL entry point. `optimizer_for()` assigns component learning rates. `project()` batches equally sized views. `run()` owns teacher initialization, gradient accumulation, scheduling, checkpoint recovery and final EMA export. Start reading at `main()` to see how flags become settings. |
| `histo/probe.py` | The labeled downstream entry point. `extract()` creates deterministic frozen CLS features. `fit()` trains and selects a linear classifier. `test()` restores that exact classifier, checks the base weights and dataset identity, and evaluates the held-out hospital. `metrics()` computes accuracy and tumor-class ROC-AUC. |
| `histo/runtime.py` | Small shared helpers for seed control, device selection, SHA-256 fingerprints, atomic checkpoint replacement and JSON-lines metrics. Fresh output directories protect prior experiments. |
| `histo/__init__.py` | Marks the Python package so the same imports work from the training, evaluation and test commands. |
| `tests/test_pipeline.py` | Builds a tiny synthetic dataset in the official WILDS on-disk layout. Tests split use, label isolation, Q/V adapters, DINO loss, EMA and metrics. With local Meta weights it also tests grouped routing, backbone gradients, stripped-feature equivalence before adaptation, and interrupted-versus-uninterrupted training. |
| `requirements.txt` | Lists runtime dependencies. Use the same resolved package versions for all model comparisons; save `python -m pip freeze` with your cluster run. |
| `PROJECT_CONTEXT.md` | Records the project decisions, collaboration context and lab constraints. The December 3 entry describes the implemented trainable-block policy. |

Run the checks with `python -m unittest discover -s tests -v`. The real-backbone checks require `DINO_REPO` and `DINO_WEIGHTS`; tests create their own temporary dataset. The code targets one GPU per training process. The default seed is 42; repeat matched configurations with other seeds to estimate variability.

Upstream references: [DINOv3 ViT implementation](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/models/vision_transformer.py), [DINOv3 attention](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/layers/attention.py), [official Camelyon17-WILDS split implementation](https://github.com/p-lambda/wilds/blob/e5ee7bbc267aebe63f7215479b1635cdb9784b80/wilds/datasets/camelyon17_dataset.py).
