# Project Context

## Status

- Repository initialized on 2026-11-30.
- Shared upstream repository: `https://github.com/mohit-cell/HistoPrompt-LoRA.git`.
- The local repository uses that shared repository as `origin`.
- GitHub write access for `vineeth-23` is confirmed.
- All current work must be performed only on `vineeth-dev-v1`; `main` and `mohit-dev-v1` are out of scope unless the user explicitly changes this decision.
- No model, dataset, training, or evaluation implementation exists yet.
- The workspace currently contains the assignment description, the reference proposal, and CVLab server instructions.
- CVLab account access is unresolved: authentication to `bigeye` failed and must be corrected by the TA before cluster setup. No credential is stored here.
- Development is design-first and incremental. Each approved phase must be implemented, tested, reviewed, and accepted before the next phase begins.
- Code quality is a grading/review concern: use pragmatic SOLID design, modular contracts, focused tests, type hints, clear naming, and concise comments for non-obvious behavior.
- The current planning artifacts are `docs/DESIGN.md` and `docs/IMPLEMENTATION_PLAN.md`; both remain drafts until user review.

## Collaboration Plan

- Sai Vineeth Kotha is responsible for the visual-prompt workstream.
- Mohit Krishna Arumalla is responsible for the LoRA workstream.
- Both contributors will work in the shared `mohit-cell/HistoPrompt-LoRA` GitHub repository.
- Prompt-only and LoRA-only modes must each work independently before the combined mode is evaluated.
- The backbone loader, data pipeline, domain metadata schema, self-supervised trainer, downstream evaluator, metric implementation, checkpoint format, and experiment configuration should be shared rather than independently duplicated.
- Prompt and LoRA modules should expose narrow interfaces and support explicit enable/disable controls so E0/E1 and component ablations do not require code forks.
- Integration decisions affecting both workstreams should be documented here after agreement.

## Assignment Core

The assignment is "Prompt/LoRA for Self-Supervised Learning." It is motivated by domain shift in natural and medical images, especially hospital-dependent staining and acquisition differences in Camelyon17.

Required outcomes:

1. Implement a vision transformer using prompts, LoRA, or both for multiple domains and train it with a self-supervised objective.
2. Evaluate the learned backbone at test time without prompt/LoRA modules.
3. Optionally evaluate whether a combination of trained prompts/LoRA improves test-time performance.

The governing user objective is to obtain better, defensible accuracy, especially on unseen domains. The submitted proposal is a reference and may be changed substantially.

## Problem Definition

- Dataset: Camelyon17-WILDS.
- Task: binary classification of normal versus tumor histopathology patches.
- Domain variable: hospital/institution metadata.
- Challenge: visual differences across hospitals can cause a representation trained on source hospitals to generalize poorly to unseen hospitals.
- Self-supervised stage: use source-domain images without tumor labels.
- Downstream stage: freeze a representation and train a consistent labeled classifier/probe.
- Evaluation: use official ID/OOD splits, with the final OOD test split untouched until model selection is complete.

## Reference Proposal - Non-Binding

The proposal suggests the following starting hypothesis:

- Start from pretrained DINOv3 ViT-S/16.
- Use the official Camelyon17-WILDS split with three source hospitals, OOD validation, and OOD test hospitals.
- Adapt without tumor labels using DINO-style teacher-student self-distillation.
- Freeze most of the backbone and train its final two transformer blocks.
- Learn prompts shared across source hospitals and additional prompts selected by hospital ID.
- Add hospital-specific rank-8 LoRA to selected attention projections.
- Remove hospital-specific prompts and LoRA for downstream OOD evaluation while retaining the adapted backbone and shared prompts.
- Evaluate using a frozen representation and a linear tumor classifier.

These are hypotheses to test, not commitments. DINOv3, the last-two-block strategy, prompt types, prompt counts, insertion depth, LoRA rank and targets, teacher design, augmentations, image resolution, objective, and experiment matrix may all change.

## Current Working Hypotheses

These choices are reasonable first implementations but remain provisional:

- Pretrained backbone: DINOv3 ViT-S/16, subject to access, compatibility, and baseline quality.
- Prompt placement: insert prompts once before the last two transformer blocks to limit backward-pass cost while allowing prompt-backbone interaction.
- Prompt types: one shared prompt bank plus source-hospital-specific prompt banks selected from official domain metadata.
- LoRA starting point: rank 8 on query and value projections in the final two blocks; compare other projection subsets and ranks if warranted.
- Trainable backbone: final two blocks initially; expand or reduce based on validation accuracy, stability, and compute.
- Teacher: mirror the student's trainable architecture and update the corresponding backbone, prompt, LoRA, and projection-head parameters by EMA. Treat alternative asymmetric teachers as later experiments.
- Image size: begin with a configurable 128x128 path only after verifying that resizing from the native 96x96 patches helps rather than harms performance.
- Compute: one 16-24 GB GPU should support development and likely ViT-S experiments using mixed precision, small microbatches, and gradient accumulation. Multiple GPUs are optional acceleration.

## Evaluation Design

The original proposal's E2 configuration combines shared and hospital-specific prompts, so it cannot isolate their individual effects. Use a more informative controlled matrix when resources permit:

- E0: pretrained backbone, no self-supervised adaptation.
- E1: backbone-only self-supervised adaptation.
- E2: backbone adaptation plus shared prompts.
- E3: E2 plus hospital-specific prompts.
- E4: E3 plus hospital-specific LoRA.

For adapted models, evaluate at least two inference modes where applicable:

1. Strict backbone-only: remove all prompt and LoRA modules. This directly satisfies the assignment.
2. Transferable shared representation: retain only modules that do not require the unseen hospital identity, such as shared prompts.

Optional test-time combinations are separate experiments and must not replace the strict backbone-only evaluation.

Use matched data, augmentations, training steps, optimizer budgets, and evaluation procedures for claims about component effects. Repeat the most important comparisons across multiple seeds when feasible.

Primary metric:

- OOD classification accuracy.

Supporting metrics:

- ROC-AUC.
- ID accuracy.
- ID-to-OOD generalization gap.
- Mean and variation across seeds.
- Trainable and total parameter counts.
- GPU hours, peak memory, and throughput.

## Data Pipeline Plan

Data preparation precedes model modification.

The self-supervised loader should return multiple augmented views, official hospital/domain metadata, and a stable sample identifier. Tumor labels must not enter the self-supervised loss or domain-routing logic.

The labeled evaluation loaders should return images, tumor labels, hospital metadata, and sample identifiers with deterministic validation/test transforms.

Before full training, verify:

- Dataset download integrity and image decoding.
- Official split sizes and domain distributions.
- No sample overlap across splits.
- Correct hospital metadata and domain routing.
- Tumor class balance without using labels in adaptation.
- Augmentation quality for histopathology.
- Batch shapes, normalization, reproducibility, worker behavior, RAM usage, and throughput.
- Whether source-domain or class imbalance warrants a controlled sampler.

The first end-to-end milestone is the E0 frozen-backbone linear-probe baseline. It validates model loading, preprocessing, splits, labels, feature extraction, metrics, and checkpointing before self-supervised complexity is introduced.

## Accuracy-Oriented Research Directions

Candidate changes to test rather than assume include:

- Stronger or pathology-specific pretrained backbones.
- DINO-style, VICReg-style, contrastive, masked-image, or hybrid self-supervised objectives.
- Shallow versus deep prompts and different prompt counts.
- Shared-only, domain-only, and shared-plus-domain prompts.
- LoRA projection targets, rank, scaling, dropout, and shared versus domain-specific adapters.
- More or fewer trainable backbone blocks.
- Hospital-balanced sampling or loss weighting.
- Histopathology-specific stain/color augmentations and normalization.
- Native 96x96 versus resized inputs and alternative patch sizes.
- Domain-module dropout during adaptation so transferable components cannot depend entirely on modules removed at inference.
- Feature choices for the downstream probe, such as CLS, pooled patch tokens, or concatenated representations.

Adopt a change only when its validation evidence, reproducibility, and compute tradeoff justify it.

## Cluster Constraints

- CVLab SSH uses port 130.
- Home directories are shared and limited; keep code and small configuration files there.
- Store datasets and large checkpoints on approved mass-storage volumes after checking whether Camelyon17 already exists in the lab.
- Inspect GPU availability and priority ownership before launching work.
- Do not reserve idle GPUs or automatically submit jobs to monopolize resources.
- Keep the data pipeline fast enough to sustain high GPU utilization and keep server RAM below lab limits.
- Start with smoke tests and monitor utilization before long jobs.
- Do not use `biglens` GPU 0 because the lab document identifies a cooling problem.

## Open Decisions

- Exact pretrained backbone and checkpoint access.
- Self-supervised objective and loss details.
- Exact official split and probe-training protocol after inspecting WILDS APIs.
- Prompt token counts, placement, initialization, and positional handling.
- LoRA target projections, rank, scaling, and shared/domain-specific structure.
- Teacher architecture, EMA schedule, temperatures, centering, and view strategy.
- Native versus resized image resolution and pathology augmentations.
- Sampling strategy for hospital and class imbalance.
- Number of seeds and compute budget.
- Cluster server/GPU priority assignment and dataset storage location.

Resolve these through small controlled experiments, not by treating the proposal as fixed.

## Security and Privacy

- Never store passwords, temporary credentials, tokens, SSH private keys, or secrets in the repository.
- Keep local and cluster secret files outside version control.
- The previously discussed temporary cluster credential must be changed after the TA restores account access.
