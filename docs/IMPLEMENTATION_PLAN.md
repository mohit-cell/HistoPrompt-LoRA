# Prompt Workstream Implementation Plan

**Status:** Draft for final user review

**Execution branch:** `vineeth-dev-v1` only

**Implementation status:** Phase 3 adapter, audit, and deterministic multi-crop policy implemented; awaiting real-data review before Phase 4

**Scope:** One prompt-only self-supervised training configuration using a fully frozen DINOv3 ViT-S/16 backbone.

## 1. Purpose and governing decisions

This plan replaces the obsolete backbone-only/shared-only/domain-prompt experiment sequence. The prompt workstream will perform one full self-supervised training run in which shared and hospital-specific prompts are trained together.

The approved method is:

- Backbone: pretrained DINOv3 ViT-S/16.
- Dataset: Camelyon17-WILDS using official splits and hospital metadata.
- SSL data: source-training images only; tumor labels are excluded from every SSL batch, model input, routing decision, and loss.
- Backbone updates: none. Patch embedding, all 12 transformer blocks, normalization layers, CLS token, and register tokens remain frozen.
- Prompt insertion: once, immediately before transformer blocks 11 and 12.
- Prompt counts: four shared tokens plus four tokens from the selected source-hospital bank.
- Prompt initialization: independent zero-mean truncated-normal values with standard deviation `0.1`.
- Hospital-prompt dropout: probability `0.5` per source image; shared prompts are never dropped.
- Teacher views: two global crops.
- Student views: the same two global crops plus six local crops.
- SSL objective: CLS-level DINO cross-view self-distillation only.
- Trainable student parameters: shared prompts, selected hospital prompts, and the temporary student projection head.
- Teacher updates: no gradients; teacher prompts and projection head are exponential-moving-average copies of the student parameters.
- Downstream feature: final LayerNorm-normalized CLS token, dimension 384.
- OOD inference: remove hospital prompts; retain only the selected final shared-prompt state.
- Strict assignment evaluation: remove every prompt. Because the backbone is frozen, this result must match the original pretrained baseline within numerical tolerance.
- Full prompt-training configurations: one. Smoke tests and evaluation modes are correctness/evaluation work, not competing SSL experiments.

The proposal is a reference only. Its trainable-final-block and multi-experiment assumptions are intentionally superseded by the mentor-approved direction above.

## 2. Incremental execution contract

Only one phase in Section 13 may be active at a time. Every phase follows:

1. Confirm scope, inputs, outputs, non-goals, and acceptance criteria.
2. Add the smallest meaningful failing test or validation check.
3. Implement only enough behavior to satisfy the approved phase.
4. Refactor without expanding behavior.
5. Run focused tests and the accumulated regression suite.
6. Record commands, resolved configuration, evidence, failures, and limitations.
7. Stop for user approval before starting the next phase.

No dataset download, checkpoint download, cluster training, push, or external-system mutation is authorized merely by approving this document. Those actions require their own explicit authorization when reached.

## 3. End-to-end system flow

```mermaid
flowchart TD
    A[Official source-training image] --> B[Drop tumor label from SSL contract]
    B --> C[Read hospital ID and stable sample ID]
    C --> D[Create 2 global and 6 local augmented views]
    C --> E[Sample hospital-prompt dropout once per image]

    D --> F[Student: 2 global + 6 local]
    D --> G[Teacher: 2 global only]
    E --> F
    E --> G

    F --> H[Frozen DINOv3 blocks 1-10]
    G --> I[Frozen DINOv3 blocks 1-10, no grad]
    H --> J[Insert student shared + optional hospital prompts]
    I --> K[Insert EMA teacher shared + optional hospital prompts]
    J --> L[Frozen blocks 11-12 with autograd to prompt inputs]
    K --> M[Frozen blocks 11-12, no grad]
    L --> N[Normalized student CLS tokens]
    M --> O[Normalized teacher CLS tokens]
    N --> P[Student projection head]
    O --> Q[EMA teacher projection head]
    P --> R[DINO loss over 14 eligible cross-view pairs]
    Q --> R
    R --> S[Backprop: student prompts and head only]
    S --> T[AdamW step after gradient accumulation]
    T --> U[EMA update teacher prompts and head]
    U --> G

    U --> V[Save reproducible checkpoint]
    V --> W[Discard SSL heads after adaptation]
    W --> X[Freeze representation and extract normalized CLS]
    X --> Y[Train linear tumor classifier with labels]
    Y --> Z[ID, OOD validation, and final OOD test metrics]
```

## 4. Dataset and split contract

### 4.1 Required dataset audit before model code

Before model implementation, inspect the installed Camelyon17-WILDS version and produce a machine-readable and human-readable audit containing:

- Dataset version and source location.
- Image count, image mode, and native size.
- Official split names, numeric split IDs, counts, and hospital distributions.
- Metadata field names, dtypes, ranges, missing values, and provenance.
- Tumor-label distribution for reporting only, never SSL routing or loss.
- Stable sample-identifier construction.
- Duplicate or overlapping sample checks across official splits.
- File-decode failures and dataset checksum/provenance where available.

The current official WILDS implementation describes 96x96 RGB patches, a binary tumor label, and metadata containing hospital, slide, and label. It maps hospital 1 to OOD validation and hospital 2 to OOD test, leaving hospitals 0, 3, and 4 in the source-training distribution. These values must be verified from the installed dataset rather than hard-coded from documentation.

### 4.2 Label isolation

WILDS may expose the tumor label both as the sample target and inside its metadata vector. The SSL adapter must remove both copies before constructing `SSLBatch`.

```text
RawSample
  image
  tumor_label
  hospital_id
  slide_id
  sample_id
  split

SSLBatch
  global_views[2]
  local_views[6]
  hospital_ids
  sample_ids
  hospital_prompt_mask

EvaluationBatch
  images
  tumor_labels
  hospital_ids
  sample_ids
```

Tests must prove that no SSL object, serialized SSL batch, representation forward call, prompt router, or DINO loss receives the tumor label.

### 4.3 Split usage

- SSL adaptation: official source `train` images only, with labels discarded.
- Linear-probe fitting: labeled official source-training data using a documented train/probe protocol.
- ID model selection/reporting: official `id_val` where available.
- OOD model selection: official OOD `val` only.
- Final result: official OOD `test`, accessed only after the configuration and prompt-source policy are frozen.
- Never use OOD validation or test hospital IDs to select a hospital-specific prompt bank.

## 5. Augmentation and multi-crop pipeline

Each source image produces two independently sampled global views and six independently sampled local views. The teacher receives the two global tensors. The student receives those same two global tensors plus all six local tensors.

### 5.1 Initial augmentation policy

The exact numeric crop ranges remain configurable and must pass visual inspection before the full run. The initial policy is:

| Operation | Global views | Local views |
| --- | --- | --- |
| Random resized crop area | `0.50-1.00` | `0.20-0.50` |
| Output size | selected global resolution, 96 or 128 | 96 |
| Horizontal flip | probability `0.5` | probability `0.5` |
| Vertical flip | probability `0.5` | probability `0.5` |
| Rotation | uniform choice of `0/90/180/270` degrees | same |
| Color jitter application | probability `0.8` | probability `0.8` |
| Brightness/contrast/saturation | magnitude `0.2` | magnitude `0.2` |
| Hue | magnitude `0.05` | magnitude `0.05` |
| Gaussian blur | mild, configurable | mild, configurable |
| Solarization | disabled | disabled |
| Grayscale | disabled initially | disabled initially |
| Normalization | checkpoint-required RGB mean/std | same |

Crop first, then resize, apply independent geometric and photometric transforms, convert to tensor, and normalize.

### 5.2 Augmentation acceptance checks

Render grids containing each original image, both global views, and all six local views. A user-reviewed sample must confirm:

- Nuclei and tissue morphology remain recognizable.
- Local crops are not routinely blank, saturated, or interpolation-dominated.
- Color jitter is strong enough to create view diversity but does not destroy stain information.
- Rotations use right angles to avoid unnecessary interpolation artifacts.
- Fixed seeds reproduce the same validation transform and reproducibly seed training workers.

Aggressive DINO defaults designed for large natural images must not be copied blindly to 96x96 pathology patches.

## 6. DINOv3 backbone and prompt insertion

### 6.1 Backbone adapter

The DINOv3 ViT-S/16 adapter must expose and validate:

- Embedding dimension: 384.
- Patch size: 16.
- Transformer blocks: 12.
- Register/storage tokens: four for the selected official checkpoint.
- Final normalization and named CLS output.
- Token ordering and patch-grid metadata.
- A controlled insertion boundary immediately before block 11, using zero-based block indices `10` and `11` as the remaining blocks.

The adapter must not depend on fragile tuple positions. It should expose named token groups and reject incompatible checkpoints clearly.

### 6.2 Prompt parameters

```text
student_shared_prompts:       [4, 384]
student_hospital_prompts:     [number_of_source_hospitals, 4, 384]
teacher_shared_prompts:       [4, 384]
teacher_hospital_prompts:     [number_of_source_hospitals, 4, 384]
```

Initialize the student banks independently with a zero-mean truncated normal, standard deviation `0.1`. Initialize teacher banks as exact copies of student banks.

For an image from source hospital `d`, insert:

```text
[CLS, 4 register tokens, 4 shared prompts,
 optional 4 hospital-d prompts, patch tokens]
```

Prompts are non-spatial. Patch-token RoPE coordinates must remain unchanged. Prompt tokens are inserted once and then propagated through both remaining blocks; they are not reinserted at every layer.

### 6.3 Hospital-prompt dropout

Sample one Bernoulli mask per source image with drop probability `0.5` and reuse it for:

- Both global views.
- All six local views.
- Student and teacher branches.

Shared prompts always remain. When hospital prompts are dropped, omit them from the sequence rather than replacing them with zero-valued tokens, because zero tokens still participate in attention.

Mixed batches may be partitioned into hospital-present and hospital-absent groups for the final two blocks, then restored to original sample order. Tests must verify equivalent results between mixed grouped execution and individual execution.

### 6.4 Gradient boundary

- Patch embedding and blocks 1-10: frozen and eligible for `torch.no_grad()` in the student.
- Blocks 11-12: all parameters frozen, but student execution must keep autograd enabled so gradients reach inserted prompts.
- Teacher branch: fully under `torch.no_grad()`.
- Backward checks must show finite nonzero prompt gradients and no backbone gradients.
- Before and after SSL, compare backbone state hashes to prove that no backbone value changed.

## 7. Student, teacher, and projection heads

Student and teacher are logical branches around the same frozen representation architecture. A single immutable backbone instance may be shared to save memory, while prompts and projection heads remain separate.

### 7.1 Student

- Processes two global and six local views.
- Owns trainable shared prompts, hospital prompt banks, and projection head.
- Receives gradients only through the approved parameter groups.

### 7.2 Teacher

- Processes the same two global tensors as the student.
- Owns no optimizer parameters and receives no gradients.
- Uses EMA copies of shared prompts, hospital prompt banks, and projection head.
- Does not require a separately updated backbone because both branches use identical frozen weights.

### 7.3 Initial projection-head specification

The initial project-specific head is deliberately smaller than the large-scale DINOv3 pretraining head:

```text
input:          normalized CLS, 384
MLP layers:     3
hidden width:   1024
bottleneck:     256
prototypes:     8192
output:         prototype logits
```

Use DINO-style normalized bottleneck/final weights. Freeze the student's last projection layer during epoch 1. Initialize the teacher head as an exact student-head copy. The head dimensions and prototype count are the main remaining model hyperparameters requiring final review before implementation.

Both heads are training-only. Discard them before downstream representation extraction.

## 8. DINO training objective

For each view, select the final LayerNorm-normalized CLS token and pass it through the corresponding projection head.

For student logits `z_s` and teacher logits `z_t`:

```text
p_s = softmax(z_s / student_temperature)
q_t = softmax((z_t - center) / teacher_temperature)
```

Detach `q_t`. Compute cross-entropy from each teacher global output to eligible student outputs:

```text
teacher global A -> student global B + six student locals
teacher global B -> student global A + six student locals
```

Exclude identical global pairs `A -> A` and `B -> B`. This yields 14 pair terms per image. Average across pairs and samples.

Initial temperatures:

- Student: fixed `0.1`.
- Teacher: linear warmup from `0.04` to `0.07` over two epochs, then fixed at `0.07`.

Initial centering proposal: an EMA teacher-output center with momentum `0.9`, updated without gradients after optimizer steps. The centering choice must be finalized before Phase 6 because official DINOv3 also supports Sinkhorn-Knopp centering.

The initial single configuration includes no:

- Tumor-label objective.
- iBOT masked-patch loss.
- KoLeo regularization.
- Gram anchoring.
- Patch-level loss.
- Backbone distillation loss outside the CLS DINO objective.

## 9. Optimization and EMA

### 9.1 Approved initial optimizer configuration

| Setting | Value |
| --- | --- |
| Optimizer | AdamW |
| Adam betas | `(0.9, 0.999)` |
| Prompt learning rate | `1e-3` |
| Prompt weight decay | `0.0` |
| Projection-head learning rate | `5e-4` |
| Projection-head weight decay | `0.04` on weights, `0.0` on bias/norm |
| Epochs | `20` |
| LR warmup | `2` epochs, linear |
| LR decay | cosine to `1e-6` |
| Effective batch | `256` source images |
| Gradient clipping | global norm `3.0` |
| Precision | FP16 autocast with gradient scaling |
| Seed | `42` |

Begin with microbatch 16 per GPU. Preserve the effective batch by adjusting accumulation:

```text
1 GPU: 16 x accumulation 16 = 256
2 GPUs: 16 x 2 x accumulation 8 = 256
```

If microbatch 16 does not fit, use microbatch 8 and double accumulation. This is a hardware accommodation, not a scientific configuration change.

### 9.2 Optimizer-step order

For every accumulation window:

1. Compute the averaged DINO loss and divide/scale correctly for accumulation.
2. Backpropagate through the student branch.
3. Unscale FP16 gradients.
4. Assert finite intended gradients and absence of backbone/teacher gradients.
5. Clip the student prompt/head global gradient norm to `3.0`.
6. Run the AdamW step.
7. Advance the learning-rate and temperature schedules by optimizer step.
8. Clear gradients.
9. Update teacher prompts and head by EMA.
10. Update the DINO center if EMA centering is selected.

### 9.3 EMA update

Schedule teacher momentum from `0.992` to `1.0` with a cosine schedule across optimizer steps:

```text
teacher = momentum * teacher + (1 - momentum) * student
```

Update every shared prompt, every hospital prompt bank, and every projection-head parameter, including hospital banks not selected in the current minibatch. Unselected student banks remain unchanged, so their teacher EMA values remain consistent.

## 10. Checkpoint and experiment record

Every resumable SSL checkpoint must include:

- Student and teacher prompt banks.
- Student and teacher projection heads.
- DINO center/state.
- Optimizer, scheduler, GradScaler, epoch, microstep, and optimizer-step state.
- RNG states for Python, NumPy, CPU PyTorch, CUDA, workers, and distributed samplers where applicable.
- Resolved configuration and configuration schema version.
- Dataset version, split fingerprint, hospital-ID mapping, and sample-count audit.
- Backbone identifier, checkpoint hash, and immutable backbone-state hash.
- Git commit and dirty-worktree indicator.
- Environment/package/CUDA/GPU information.
- Training metrics, throughput, peak memory, and elapsed GPU time.

Do not commit datasets, pretrained weights, checkpoints, credentials, caches, rendered augmentation grids, or run logs to Git.

Resume tests must prove that the next optimizer step matches an uninterrupted deterministic run within the selected numerical tolerance.

### 10.1 Local checkpoint-save policy

Checkpoints must be written to the configured run-local checkpoint directory on
the training host during the run, rather than kept only in memory or written
only at the end. The default layout is:

```text
<output_root>/<run_name>/checkpoints/
  latest.pt
  epoch-0001-step-00001000.pt
  best-validation.pt        # only when a validation criterion is defined
```

- Save a resumable checkpoint at the end of every epoch and at a configurable
  step interval (default: every 1,000 optimizer steps).
- Write to a temporary file, flush it, and atomically rename it to avoid a
  partially written checkpoint after interruption.
- Keep `latest.pt` plus the most recent configurable number of epoch/step
  checkpoints (default retention: 3); never delete the only resumable copy.
- Save the final student and EMA teacher states separately after successful
  completion, and verify that each saved file can be loaded before reporting
  the run as complete.
- The checkpoint directory must be outside Git and must be included in the run
  manifest, including its host path, file sizes, SHA-256 hashes, and save time.
- If the training host uses ephemeral storage, copy completed checkpoints to an
  approved persistent CVLab/NFS location after each successful save. Copying to
  a personal workstation is an optional backup, not the only recovery copy.

## 11. Post-SSL representation and linear probe

### 11.1 Prompt-state export

After SSL:

- Discard both projection heads for feature extraction.
- Preserve both final student and EMA teacher prompt banks in the training checkpoint.
- Export the selected downstream prompt bank separately with provenance.

Default policy: use EMA teacher prompts because they are smoothed across training. If the user elects to compare final-student and EMA-teacher prompt states, perform that comparison only on allowed validation splits using the same probe protocol, then freeze the choice before final OOD testing. This is evaluation of one SSL run, not another SSL training configuration.

### 11.2 Feature extraction

For every evaluation mode:

```text
image -> frozen DINOv3 -> selected prompt mode
      -> final LayerNorm -> CLS token [384]
```

Do not concatenate prompt, register, or patch tokens into the classifier input. Cache features only when the cache key includes dataset/split fingerprint, checkpoint hash, prompt source and mode, preprocessing resolution, normalization, and code/config version.

### 11.3 Linear classifier

Train one linear tumor classifier protocol consistently for each representation mode:

```text
Linear(384, 2) -> cross-entropy
```

Only classifier parameters receive gradients. Finalize classifier optimizer, class handling, and stopping rules after the dataset audit and E0 baseline; keep them identical across E0 and prompt evaluation modes.

### 11.4 Required evaluation modes

1. **E0 pretrained baseline:** no SSL adaptation and no prompts.
2. **Strict stripped checkpoint:** trained checkpoint with all prompts removed. It must match E0 within tolerance because the backbone never changed.
3. **Primary transferable OOD mode:** selected shared prompts only; no hospital prompt is available or inferred for an unseen hospital.
4. **Source diagnostic:** selected shared prompts plus correctly routed source-hospital prompts, reported only on known source hospitals.

Report OOD accuracy as primary. Also report ROC-AUC, ID accuracy, ID-to-OOD gap, trainable/total parameters, peak memory, throughput, GPU hours, and seed limitations.

The single combined prompt run cannot isolate the causal contributions of shared and hospital prompts. State this limitation explicitly and do not claim a component ablation.

## 12. Shared interfaces and target repository structure

```text
configs/
  data/
  model/
  experiment/
src/histoprompt_lora/
  config/
  data/
    contracts.py
    camelyon17.py
    transforms.py
    audit.py
  models/
    contracts.py
    backbones/dinov3.py
    prompts/domain_prompts.py
    representation.py
  ssl/
    dino_head.py
    dino_loss.py
    ema.py
  training/
    trainer.py
    checkpointing.py
  evaluation/
    features.py
    linear_probe.py
    metrics.py
  utils/
tests/
  unit/
  integration/
  smoke/
scripts/
docs/
```

This is a target layout, not permission to create all files at once. Introduce each file only when its approved phase needs it.

## 13. Step-by-step implementation phases

### Phase 0 - Final design reconciliation

**Work**

- Review this plan and resolve Section 14.
- Update `docs/DESIGN.md` to remove the obsolete trainable-final-block and E1/E2/E3 prompt sequence.

**Gate**

- User approves this plan and the reconciled design.
- No application code begins before approval.

### Phase 1 - Repository foundation

**Red checks**

- Package import test fails because the package does not exist.
- Configuration validation test fails for a minimal typed configuration.

**Implementation**

- Create the minimal installable Python/PyTorch package.
- Add configuration loading/validation, testing, formatting, linting, and reproducibility utilities.
- Add documented local verification commands.

**Gate**

- Clean installation, import, configuration test, formatter, linter, and test runner pass.
- User approves before dataset contracts begin.

### Phase 2 - Typed data contracts and synthetic pipeline

**Red checks**

- SSL construction rejects any tumor-label field.
- Mixed hospital IDs and stable sample IDs do not yet batch correctly.

**Implementation**

- Add `RawSample`, `SSLBatch`, and `EvaluationBatch` contracts.
- Add a synthetic multi-hospital dataset.
- Add reproducible DataLoader worker seeding.
- Add a preliminary multi-view interface without real-image policy.

**Gate**

- Contract, label-isolation, mixed-domain, shape, dtype, error-path, and reproducibility tests pass without external data.

### Phase 3 - Camelyon17-WILDS audit and pipeline

**Prerequisites**

- Explicit authorization for dataset access or download.
- Approved dataset/storage location.

**Red checks**

- Mocked WILDS metadata proves the adapter would accidentally pass metadata label `y` unless explicitly removed.
- Split/domain audit checks fail on deliberately corrupted fixtures.

**Implementation**

- Implement the WILDS adapter using official split and metadata APIs.
- Derive a stable sample ID without inferring the hospital from filenames.
- Produce the required dataset audit.
- Implement deterministic evaluation transforms.
- Implement the two-global/six-local pathology augmentation pipeline.
- Render an approved augmentation grid from a small subset.
- Measure decode failures, RAM, worker behavior, and DataLoader throughput.

**Gate**

- User reviews dataset fields, split/domain counts, label-isolation evidence, and augmentation grids.
- All questions about actual installed metadata are resolved before model code.

### Phase 4 - DINOv3 checkpoint and E0 baseline

**Prerequisites**

- Explicit authorization to obtain/use the official checkpoint.

**Red checks**

- Checkpoint metadata incompatibility and hash mismatch fail clearly.
- Frozen-feature extraction tests fail before the adapter exists.

**Implementation**

- Load and validate DINOv3 ViT-S/16 and its official preprocessing requirements.
- Implement named CLS/register/patch output and block metadata.
- Freeze every backbone parameter and verify state hashes.
- Compare native 96 and resized 128 preprocessing only through the frozen E0 baseline and allowed validation data; freeze the selected resolution before SSL.
- Implement deterministic feature caching, the linear probe, and metrics.

**Gate**

- E0 source/ID/OOD-validation results, preprocessing choice, runtime, and checkpoint provenance are reviewed.
- No final OOD test is accessed.

### Phase 5 - Prompt module and late-insertion adapter

**Red checks**

- Token order, count, positional semantics, mixed routing, dropout grouping, and disabled-mode equivalence tests initially fail.

**Implementation**

- Implement shared and hospital prompt banks with exact initialization.
- Implement official-metadata routing for mixed-domain batches.
- Insert prompts once before the last two blocks.
- Implement hospital-prompt dropout and grouped variable-length execution.
- Implement `disabled`, `shared`, and `shared_and_domain` inference modes without separate backbone copies.

**Gate**

- Disabled mode matches unmodified DINOv3 within tolerance.
- Only selected student prompt banks receive intended gradients.
- Patch coordinates and named outputs remain correct.

### Phase 6 - DINO head, loss, EMA, and trainer on synthetic data

**Red checks**

- DINO pair enumeration, centering, temperatures, EMA arithmetic, teacher detachment, optimizer groups, and resume equivalence tests initially fail.

**Implementation**

- Implement the temporary projection head.
- Implement the 14-pair CLS DINO loss.
- Implement teacher initialization and prompt/head EMA.
- Implement accumulation-aware optimizer, schedules, FP16 scaling, clipping, checkpointing, and metric logging.
- Prove labels cannot reach the loss.

**Gate**

- Deterministic CPU synthetic training passes.
- Teacher receives no gradients; backbone values do not change; intended student gradients are finite and nonzero.
- Save/resume equivalence passes.

### Phase 7 - Small real-data integration smoke test

**Prerequisites**

- Explicit authorization to use a GPU.
- Select an available permitted GPU; never use `biglens` GPU 0.

**Implementation**

- Run 100-500 optimizer steps on a small source-training subset.
- Start with microbatch 16; reduce only if required while preserving effective batch through accumulation.
- Monitor loss, teacher/student entropy, prompt norms, gradient norms, EMA distance, NaNs, collapse indicators, throughput, utilization, and peak memory.
- Reload the checkpoint and verify the next step.

**Gate**

- User reviews smoke evidence.
- Any material scientific change is versioned, justified, and retested; no silent mid-run tuning.

### Phase 8 - Single full prompt-only SSL run

**Implementation**

- Freeze the resolved configuration.
- Run 20 epochs on the complete official source-training split.
- Save periodic resumable checkpoints and the final student/EMA states.
- Do not inspect final OOD test metrics.

**Gate**

- Training completes or a failure is honestly recorded.
- Checkpoint provenance, backbone immutability, trainable parameter counts, loss/entropy curves, memory, throughput, and GPU time are complete.

### Phase 9 - Downstream probe and validation

**Implementation**

- Discard SSL heads for feature extraction.
- Extract normalized CLS features for E0, strict stripped, shared-only, and source-diagnostic modes.
- Fit identical linear probes using labels only at this downstream stage.
- Verify strict stripped features/results match E0 within tolerance.
- If approved, compare final-student versus EMA-teacher shared prompts on allowed validation splits and freeze the prompt-source choice.
- Report source, ID-validation, and OOD-validation metrics.

**Gate**

- User approves the frozen downstream prompt source, probe protocol, and final-test configuration.

### Phase 10 - Final OOD test and report evidence

**Prerequisite**

- Explicit user authorization after configuration freeze.

**Implementation**

- Evaluate the final OOD test split once under the frozen protocol.
- Report strict stripped and primary shared-prompt results separately.
- Report the source-hospital prompt mode only as an ID diagnostic.
- Record negative results, limitations, single-seed uncertainty, parameters, memory, throughput, and GPU cost.
- Preserve exact reproduction commands and environment information.

**Gate**

- Every reported number traces to a split fingerprint, resolved configuration, checkpoint hash, prompt source, feature cache key, and code commit.

## 14. Final review items before Phase 1

The following details remain for explicit review; they do not authorize implementation:

1. Projection head: approve or revise the proposed 3-layer, width-1024, bottleneck-256, 8192-prototype head.
2. DINO centering: approve EMA centering with momentum `0.9` or select Sinkhorn-Knopp.
3. Augmentation: approve the proposed crop ranges and photometric magnitudes after the real-data visual audit.
4. Resolution: allow E0 validation to select native 96 or resized 128 before the one SSL run.
5. Downstream prompt source: default to EMA teacher shared prompts, or predeclare final student shared prompts; alternatively allow validation-only selection from the same SSL checkpoint.
6. Linear probe: finalize optimizer, class handling, stopping rule, and seed policy after the dataset audit.
7. Compute: confirm whether the single configuration may be replicated across seeds; if not, report single-seed uncertainty explicitly.
8. Final OOD test authority: identify who may authorize and execute the one final test evaluation.

## 15. Change-control policy

- Hardware-only changes to microbatch, accumulation, workers, and GPU topology are allowed when effective batch and optimization semantics remain fixed.
- Correctness or stability failures may justify scientific changes after documentation and review.
- Performance-driven changes may use source, ID-validation, or OOD-validation evidence only.
- Never tune on final OOD test data.
- A material configuration change requires a new resolved configuration and a clean restart or explicitly compatible checkpoint.
- Record failed attempts and negative results; never overwrite them to make the final method appear predetermined.
