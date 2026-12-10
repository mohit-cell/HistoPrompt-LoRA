# Project Context

## Deep-prompt experiment (approved 2026-12-09)

The user approved a separate third experiment using true all-layer deep prompts.
This run starts from the original pretrained DINOv3 checkpoint, keeps every
backbone parameter frozen, and trains separate shared and strictly routed
hospital-specific prompt banks before all 12 transformer blocks plus the
temporary student DINO head. Hospital-specific prompt dropout remains 0.5 per
source image, with one mask reused across views and teacher/student branches.
Deep prompts are layer-local: inserted after CLS/register tokens before each
block and removed after that block, so sequence length does not grow. Outputs
must use a new output/ssl_deep_20/ directory; all prior checkpoints remain
unchanged. Full training is blocked until the deep model passes focused tests
and a CUDA smoke test.

## Embedding diagnostics (approved 2026-12-10)

For final evaluation, compare original DINOv3, frozen shared-prompt
adaptation, and last-two-block adaptation using identical deterministic sample
IDs and preprocessing. `scripts/plot_embedding_analysis.py` saves 384-
dimensional CLS embeddings, PCA/t-SNE views colored by tumor label and
hospital, and quantitative cluster metrics. Run on OOD validation first; only
after model and plot settings are frozen may the same diagnostic be repeated on
OOD test. Confusion matrices and ROC/PR curves must use predictions from the
selected mini-batch linear probe, not a new test-tuned classifier.

## Approved follow-up configuration

Strict hospital updates are required for new runs: hospital banks are separate
Parameters, so absent/dropped banks retain grad=None over an accumulation window.
AdamW skips their weight decay, momentum and step counters; teacher prompt EMA
also skips inactive banks. Mixed windows update the union of retained hospitals.
Legacy packed-bank checkpoint evaluation remains supported, but training resume
into strict mode is rejected. Existing checkpoints and results are unchanged.

User approved a separate last-two-block plus hospital-prompt-dropout experiment.
See `docs/LAST_TWO_EXPERIMENT.md`. Frozen mode remains the default; `last_two`
uses student block LR 1e-5 and teacher block EMA. Historical frozen run and backups
are preserved. Tensor tests require the cluster PyTorch environment before launch.
Prior OOD-test exposure must be disclosed for this follow-up experiment.

## Status

- Repository initialized on 2026-11-30.
- Shared upstream repository: `https://github.com/mohit-cell/HistoPrompt-LoRA.git`.
- The local repository uses that shared repository as `origin`.
- GitHub write access for `vineeth-23` is confirmed.
- All current work must be performed only on `vineeth-dev-v1`; `main` and `mohit-dev-v1` are out of scope unless the user explicitly changes this decision.
- No model, dataset, training, or evaluation implementation exists yet.
- The workspace currently contains the assignment description, the reference proposal, and CVLab server instructions.
- CVLab account and GPU visibility are confirmed through the VPN: on 2026-12-02, user `vineeth` authenticated through `bigeye` to `biglens` and successfully ran `nvidia-smi`. GPUs 1-3 are NVIDIA GeForce RTX 2080 Ti devices with 11,264 MiB each and were idle at the time of the check. GPU 0 reported an unknown device-handle error and must not be used, consistent with the lab's cooling warning. GPU device nodes are accessible to the account. System Python on `biglens` does not include PyTorch, so an approved environment must be created before a CUDA smoke test or training run. No credential is stored here.
- Additional host check on 2026-12-02: `bigiris` was reachable but rejected the `vineeth` account credential, suggesting that the account is not synchronized or authorized there. `bignet` authentication succeeded and exposed four NVIDIA TITAN Xp GPUs with 12,288 MiB each, but all four were heavily occupied at the time of inspection (about 8.8 GB used and 86-98% utilization). No credential is stored here.
- Additional host check on 2026-12-03: `bigpupil` exposed four idle NVIDIA GeForce RTX 2080 Ti GPUs with 11,264 MiB each. In the `histoprompt` Micromamba environment, PyTorch `2.15.0+cu132` and torchvision `0.29.2+cu132` successfully initialized CUDA and passed a matrix-multiplication tensor test on physical GPU 1. Biglens remains unsuitable: all GPUs returned `cuInit=999` despite `nvidia-smi` visibility.
- Development is design-first and incremental. Each approved phase must be implemented, tested, reviewed, and accepted before the next phase begins.
- Code quality is a grading/review concern: use pragmatic SOLID design, modular contracts, focused tests, type hints, clear naming, and concise comments for non-obvious behavior.
- `docs/IMPLEMENTATION_PLAN.md` was rewritten on 2026-12-03 as the detailed step-by-step prompt-workstream plan for one combined shared-plus-hospital prompt SSL run. It remains pending final user review; no implementation is authorized yet. `docs/DESIGN.md` still contains obsolete trainable-backbone and multi-experiment sections and must be reconciled in Phase 0 before application code begins.
- Read-only Camelyon17-WILDS schema inspection completed on 2026-12-03 from the official WILDS implementation and dataset page. No Camelyon17 files or installed application code are present in this workspace, so local counts, distributions, decoding, and storage location remain unverified. Official implementation facts to verify after locating the lab copy: version 1.0; native RGB patches 96x96; binary tumor target indicating tumor in the central 32x32 region; metadata source columns used by the adapter include `center`, `slide`, `patient`, `node`, `x_coord`, `y_coord`, and `tumor`; WILDS item metadata is exposed as `['hospital', 'slide', 'y']`, where `y` duplicates the target. Official split IDs are `train=0`, `id_val=1`, `test=2`, and OOD `val=3`; center 1 is assigned OOD validation and center 2 OOD test, with source centers 0, 3, and 4 retaining their official train/id_val assignments. The adapter constructs patch paths from patient/node/x/y and must not infer hospital from filenames. The official `mixed-to-test` scheme is not allowed for this project; use `official` only. The WILDS package may download about 10.66 GB compressed, so no download is authorized yet.
- CVLab storage check on 2026-12-03: `biglens:/data/add_disk0` is an 11 TB shared filesystem with only 22 GB available and reported 100% use; this is insufficiently safe for a roughly 10.66 GB compressed Camelyon17 archive plus extracted data. No dataset download was started. The `/home` mount is shared and limited; do not place the dataset there. Before download, identify another approved mass-storage/NFS path with adequate free space and confirm whether Camelyon17 already exists there. The broad `find` over `/home` produced expected permission-denied messages for other users' directories and did not constitute a complete dataset inventory.
- A follow-up `df -hT` check on 2026-12-03 found `bigtensor.cs.stonybrook.edu:/data` mounted at `/nfs/bigtensor.cs.stonybrook.edu` with 111 GB free. This is the suitable candidate for the dataset, pending a write-permission check and a scoped search for an existing Camelyon17 copy. Do not use the 16 GB `small_data` submount or the nearly-full shared `/home` mount.
- CVLab environment check on 2026-12-03: Conda is not available on `biglens`; system Python is `/usr/bin/python3` 3.12.3, `venv` is available, PyTorch is not installed, and pip is not available through the system Python command. Use a project-specific `venv`/pip environment rather than system Python or Conda. Do not create or install it until the user authorizes Phase 1.
- Camelyon17-WILDS v1.0 was downloaded and extracted on 2026-12-03 to `/nfs/bigtensor.cs.stonybrook.edu/vineeth/datasets/camelyon17_v1.0`. The archive passed `gzip -t`, extraction produced both `metadata.csv` and `patches/`, and the dataset occupies about 11 GB with roughly 90 GB remaining on the NFS mount. The archive remains alongside the extracted dataset. No data is stored in the repository.
- Dataset audit completed on 2026-12-03: `metadata.csv` has 455,954 rows, an unlabeled first index column plus `patient,node,x_coord,y_coord,tumor,slide,center,split`, and zero missing values in every named field. Raw CSV `split` contains only 410,359 rows with `0` and 45,595 with `1`; this is expected because the official WILDS adapter overrides all center 1 rows to OOD `val=3` and all center 2 rows to OOD `test=2`, while retaining raw split values for centers 0, 3, and 4. Effective official counts are: source train `302,436` (centers 0/3/4 with raw split 0), source ID validation `33,560` (centers 0/3/4 with raw split 1), OOD validation `34,904` (center 1), and OOD test `85,054` (center 2). Tumor labels are exactly balanced overall (`227,977` each); source train is nearly balanced (`205,031` normal and `205,328` tumor). Centers are distributed as 0=`59,436`, 1=`34,904`, 2=`85,054`, 3=`129,838`, 4=`146,722`; slides span IDs 0-49. The first CSV column is a row index, not a model feature or domain field, and must not enter the SSL contract.
- Final dataset path/decode audit completed on 2026-12-03: PNG count equals metadata rows (`455,954`), all generated metadata paths exist, all `(patient,node,x_coord,y_coord)` keys are unique, and effective split counts reproduce the official mapping exactly. The sampled image check loaded all sampled files at `96x96`; the reported 101 mode mismatches were valid `RGBA` images, not decode failures. The loader must call `convert('RGB')` before transforms, matching the official WILDS adapter, and then enforce tensor shape `3x96x96`.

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

The mentor approved the following prompt-workstream direction on 2026-12-02. It supersedes the earlier E1/E2/E3 prompt-training matrix:

- Pretrained backbone: DINOv3 ViT-S/16, subject to access, compatibility, and baseline quality.
- Prompt placement: insert prompts once before the last two transformer blocks to limit backward-pass cost while allowing prompt-backbone interaction.
- Prompt types: train one shared prompt bank and source-hospital-specific prompt banks together in a single SSL configuration; select the hospital bank using official domain metadata. Hospital-prompt dropout is approved within this same run so the shared bank is explicitly trained without hospital prompts on a subset of samples.
- Prompt initialization: initialize both shared and hospital-specific prompt embeddings independently from a zero-mean truncated-normal distribution with standard deviation 0.1, within the mentor-approved 0.1-0.2 range. Seed initialization reproducibly and validate initial prompt and patch-token norms before the full run.
- Intended prompt roles: shared prompts should encode source-hospital-common, transferable histopathology structure, while routed hospital prompts should absorb site-specific staining, scanner, acquisition, and tissue-distribution effects. This separation is an inductive bias from sharing/routing, not an identified or guaranteed disentanglement; the combined-only experiment cannot attribute learned information to either bank independently.
- Trainable SSL parameters: freeze the entire pretrained backbone, including the final two blocks. Update the student prompt tokens and temporary student projection head by gradient descent; update the corresponding teacher prompt state and teacher projection head by EMA. Discard both projection heads after SSL.
- Experiment scope: do not run separate backbone-only, shared-only, or shared-plus-domain SSL training experiments for the prompt workstream. A frozen pretrained baseline and multiple inference modes remain necessary evaluations, not additional SSL experiments.
- LoRA starting point: rank 8 on query and value projections in the final two blocks; compare other projection subsets and ranks if warranted.
- Teacher/objective: use DINO-style multi-crop self-distillation. The teacher receives two global crops; the student receives those two global crops plus six local crops. Optimize the student prompts and temporary projection head; update the teacher prompt state and projection head by EMA; keep all backbone blocks frozen.
- SSL loss: the mentor approved the CLS-level DINO self-distillation loss. Pass each view's final normalized CLS token through its branch's projection head, center and sharpen the stop-gradient teacher outputs, and minimize cross-entropy from each teacher global view to the eligible student global/local views while excluding identical global-view pairs. For the initial single configuration, do not add iBOT, KoLeo, Gram, tumor-label, or patch-level losses.
- Crop constraint: Camelyon17 patches are only 96x96, so local crops must retain diagnostically meaningful tissue and be resized to a ViT-compatible input size. Avoid local views whose effective field of view or token grid is too small to support a meaningful teacher target.
- Image size: begin with a configurable 128x128 path only after verifying that resizing from the native 96x96 patches helps rather than harms performance.
- Downstream representation: use the final LayerNorm-normalized CLS token as the fixed feature for the linear tumor classifier in every evaluation mode. Do not concatenate prompt or patch tokens into the classifier input.
- Compute: the currently verified `biglens` GPUs provide about 11 GB each, not the previously assumed 16-24 GB. Begin with mixed precision, small microbatches, gradient accumulation, and measured memory smoke tests; use a larger approved GPU host only if the verified configuration does not fit. Multiple GPUs are optional acceleration rather than a requirement.
- Approved initial optimization configuration: AdamW with prompt learning rate 1e-3 and zero prompt weight decay; projection-head learning rate 5e-4, weight decay 0.04 on weights, and zero decay on biases/norm parameters; betas (0.9, 0.999); 20 epochs; two-epoch linear warmup followed by cosine decay to 1e-6; effective batch size 256; EMA momentum cosine-scheduled from 0.992 to 1.0; student temperature 0.1; teacher temperature warmed from 0.04 to 0.07 over two epochs; global gradient clipping at 3.0; FP16 autocast with gradient scaling; projection-head last layer frozen for epoch 1; seed 42.
- Configuration revision policy: memory-only changes to per-device microbatch, gradient accumulation, worker count, and execution topology are allowed when the effective batch and optimization semantics remain fixed. Scientific changes may be made only in response to correctness/stability diagnostics or source/ID/OOD-validation evidence, must be documented with rationale, and must never use the final OOD test split. Do not silently change scientific hyperparameters partway through a run; restart or version the run when a material setting changes.

## DINOv3 Viability Check

- The official DINOv3 release includes a 21M-parameter ViT-S/16 backbone with 12 transformer blocks, 384-dimensional tokens, four storage/register tokens, and patch size 16.
- The official ViT-S/16 weights exist, but access is gated. The current environment received an unauthenticated `GatedRepo` response from the official Hugging Face repository; checkpoint access must be accepted and authenticated before the weights can be downloaded and verified. No checkpoint was downloaded during this check.
- Late prompt insertion is technically feasible through a narrow backbone adapter because the official implementation exposes the blocks as a `ModuleList`. The adapter can run the first ten blocks, insert prompts as non-spatial prefix tokens before the patch-token suffix, and run the final two blocks.
- DINOv3's RoPE attention derives the number of non-spatial prefix tokens from the sequence length minus the spatial patch grid, so added prompts can remain non-spatial without shifting patch coordinates. The adapter must still preserve the order `[CLS, storage/register, prompts, patches]` and explicitly separate prompt tokens from patch tokens in its outputs.
- Native 96x96 and resized 128x128 inputs are both technically valid multiples of patch size 16, producing 6x6 and 8x8 patch grids respectively. Technical compatibility does not establish accuracy: E0 must compare the approved preprocessing choices on OOD validation before the resolution is fixed.

## Evaluation Design

The prompt workstream will train one SSL configuration:

- Frozen pretrained DINOv3 backbone.
- Shared prompts plus the hospital-specific bank selected for each source sample.
- No tumor labels in the SSL objective or routing.
- No backbone weight updates.

Evaluate the single trained checkpoint in three modes:

1. Strict backbone-only: remove all prompts. Because the backbone never changes, this must reproduce the frozen pretrained baseline within tolerance and satisfies the required stripped evaluation.
2. Transferable shared representation: retain shared prompts and remove hospital-specific prompts for unseen-hospital evaluation. This is the primary learned OOD representation.
3. Source-domain diagnostic: retain shared and correctly routed hospital-specific prompts only on known source hospitals; do not report it as an unseen-hospital result.

Use the approved hospital-prompt dropout within the same training run with probability 0.5. Draw one dropout decision per source image and reuse it for every global/local crop and for both the student and teacher branches, preventing inconsistent conditioning within a teacher-student target pair. Shared prompts are always retained. This balances shared-only and shared-plus-hospital training examples, avoids a second training experiment, and reduces train/evaluation mismatch. Treat 0.5 as the fixed single-run configuration rather than a tuning parameter.

This single-training-run design cannot attribute gains separately to shared and hospital-specific prompts. Report that limitation explicitly and do not claim a component-level ablation.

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

Before any implementation begins, review Camelyon17-WILDS and its official API/schema in detail. Document the meaning, type, provenance, and permitted use of every field needed by the project, including image data, tumor label, hospital/domain metadata, official split identifiers, and stable sample identifiers. Report that understanding to the user and resolve any questions or ambiguities with the user before writing code.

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
- Shallow versus deep prompts and different prompt counts.
- Shared-only, domain-only, and shared-plus-domain prompts.
- LoRA projection targets, rank, scaling, dropout, and shared versus domain-specific adapters.
- More or fewer trainable backbone blocks.
- Hospital-balanced sampling or loss weighting.
- Histopathology-specific stain/color augmentations and normalization.
- Native 96x96 versus resized inputs and alternative patch sizes.
- Domain-module dropout during adaptation so transferable components cannot depend entirely on modules removed at inference.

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
- Exact DINO centering implementation and projection-head dimensions/prototype count.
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

## Phase 1 Foundation (2026-12-03)

- CVLab has no Conda installation and system Python has no PyTorch; use a project-local `venv`/pip environment when setup is authorized.
- The repository foundation now includes a `pyproject.toml`, typed host-independent configuration, optional dependency-safe seeding utilities, example configuration, and standard-library tests.
- Phase 1 verification passed with `PYTHONPATH=src python3 -m unittest discover -s tests -v`, bytecode compilation, and `git diff --check`. PyTorch/model/data code is intentionally deferred to later approved phases.
- Phase 2 adds dependency-neutral `RawSample`, `SSLBatch`, `EvaluationBatch`, and `SyntheticView` contracts plus a deterministic multi-hospital fixture. Eleven tests pass; SSL batches contain no tumor-label field, while evaluation batches retain labels for downstream use only.
- Phase 3 adds the Camelyon17 metadata adapter with official center/split mapping, stable sample paths, an integrity audit, and a deterministic 2-global/6-local Pillow crop policy. The implementation is dependency-lazy; the actual CVLab audit/render/throughput run remains a review step before model work.
- Phase 4 begins with a lazy DINOv3 ViT-S/16 adapter based on Meta's official local `torch.hub` entry `dinov3_vits16`. It validates 384-dimensional embeddings, 16-pixel patches, and 12 transformer blocks, freezes all parameters, and exposes normalized CLS extraction. PyTorch/checkpoint loading remains pending on CVLab because the local machine has no PyTorch environment.
- The implementation plan is prompt-only; all LoRA-specific workstream, integration, and handoff content was removed from both implementation-plan copies on 2026-12-03. The existing Python package directory retains its historical `histoprompt_lora` identifier for compatibility; it is not an active LoRA implementation.
- Checkpoint policy added on 2026-12-03: save resumable local-host checkpoints every epoch and by configurable step interval (default 1,000 steps), atomically maintain `latest.pt`, retain recent copies, verify loads, and copy completed files to persistent CVLab/NFS storage when local storage is ephemeral.
- E0 smoke test on BigPupil GPU 1 passed on 256 class-balanced samples per split (2 probe epochs): ID validation accuracy 0.6016 / ROC-AUC 0.6639; OOD validation accuracy 0.4414 / ROC-AUC 0.4144. These are pipeline sanity metrics only, not final performance; no OOD test data was used.
- Full E0 baseline completed on BigPupil GPU 1 using the frozen official DINOv3 ViT-S/16 checkpoint and all official source/ID/OOD-validation splits (20 linear-probe epochs): ID validation accuracy 0.87685 / ROC-AUC 0.92740; OOD validation accuracy 0.77541 / ROC-AUC 0.86403. The final OOD test split was not accessed.
- Prompt integration smoke test passed on BigPupil GPU 1: disabled mode maximum difference from the unwrapped frozen backbone was `0.0`; shared mode produced 4 prompt tokens; shared-plus-hospital mode produced 8; only `prompt_bank.shared` and `prompt_bank.hospital` were trainable.
- Synthetic DINO smoke test passed on BigPupil GPU 1: loss `4.88913` was finite, teacher parameters received no gradients, and the expected 14 teacher/student cross-view pairs were evaluated. Full accumulation-aware trainer and save/resume equivalence remain before real-data SSL.
- Phase 6 trainer/checkpoint scaffolding is now implemented: gradient accumulation with partial-window flush, frozen teacher EMA updates, atomic resumable checkpoints containing optimizer/loss/RNG state, and focused syntax/contract tests. A real PyTorch save/resume equivalence smoke is still required on BigPupil before Phase 6 can be accepted.
- Phase 6 GPU gate passed on BigPupil GPU 1: the synthetic accumulation/checkpoint smoke reported `max parameter difference: 0.0` and `resume equivalent: True`.
- Prompt SSL training completed through epoch 20 on BigPupil GPU 3. Epochs 1-5 are in `output/ssl_final_v2/checkpoints`, epochs 6-12 in `output/ssl_final_12/checkpoints`, and epochs 13-20 in `output/ssl_final_20/checkpoints`; the final checkpoint is format 2 at optimizer step 378,040 with both temporary projection-head states present.
- During all 20 SSL epochs, every DINOv3 backbone parameter remained frozen and excluded from the optimizer. Only student shared prompts, student hospital-specific prompts, and the temporary student projection head received gradients; teacher prompts/head were EMA copies. “Prompt-disabled control” therefore uses the same unchanged DINOv3 backbone with prompt tokens omitted.
- Downstream evaluation entry point added as `scripts/run_prompt_probe.py`. It loads the unchanged frozen DINOv3 backbone together with the learned student prompt modules from the format-2 SSL checkpoint, discards the temporary SSL heads, defaults to shared-only prompts for transferable unseen-hospital evaluation, fits a labeled source-train linear probe, and reports source ID validation and OOD validation metrics without accessing OOD test. Here, “adapted representation” means frozen DINOv3 plus learned prompts; the backbone weights were never adapted. Focused and full local test suites pass (39 tests).
- Full shared-prompt downstream probe completed on all source-train, source-ID-validation, and OOD-validation images using the epoch-20 checkpoint: ID accuracy `0.88415`, ID ROC-AUC `0.94799`; OOD-validation accuracy `0.79590`, OOD-validation ROC-AUC `0.89333`. The earlier frozen prompt-disabled E0 baseline was ID accuracy `0.87685`, ID ROC-AUC `0.92740`; OOD-validation accuracy `0.77541`, OOD-validation ROC-AUC `0.86403`. These are validation results only; the official OOD test split remains unused.
- Added `scripts/compare_prompt_modes.py` to directly compare shared versus disabled CLS features on identical images and report learned prompt statistics before final OOD-test access. Full local suite now passes 41 tests.
- The completed run did not save a pre-training prompt snapshot; format-2 checkpoints save the current student/teacher states and post-checkpoint RNG, not the initialization tensors. Added `scripts/compare_prompt_checkpoints.py` to compare prompt banks from the corrected epoch-1 checkpoint against epoch 20, explicitly labeling this as an after-epoch-1 proxy rather than an exact initialization comparison. Full local suite now passes 43 tests.
- Direct prompt-effect diagnostic on 32 source-training images confirmed that shared prompts are active: shared-versus-disabled normalized CLS mean absolute difference `0.30636`, maximum difference `1.78188`, and mean cosine similarity `0.63983`. Final epoch-20 prompt statistics were shared mean `-0.00309`, std `0.21901`, norm `8.58155`; hospital mean `0.00071`, std `0.22611`, norm `15.34715` (initialization target std was `0.1`). Therefore the near-small classification-metric gap is not caused by prompts being ignored; prompts materially alter features, but did not improve this linear-probe result over the disabled control. These are source/validation diagnostics only; OOD test remains unused.
- Epoch-1-to-epoch-20 prompt-bank comparison: shared prompt std increased from `0.15561` to `0.21901`, mean absolute change `0.15213`, L2 change `7.44153`, relative L2 change `1.22038`, flattened cosine `0.52982`; hospital prompt std increased from `0.15123` to `0.22611`, mean absolute change `0.16700`, L2 change `14.46314`, relative L2 change `1.40899`, flattened cosine `0.41806`. This demonstrates substantial optimization movement, but is not an exact initialization comparison because no pre-training prompt snapshot was saved.
- Controlled full probe comparison with fixed seed `123`, identical probe configuration, and no OOD-test access: shared prompts achieved ID accuracy `0.89434` / ROC-AUC `0.95765` and OOD-validation accuracy `0.79020` / ROC-AUC `0.93304`; disabled prompts achieved ID accuracy `0.87905` / ROC-AUC `0.95100` and OOD-validation accuracy `0.80011` / ROC-AUC `0.90641`. Thus shared prompts improved ID metrics and OOD ranking (ROC-AUC +2.66 points) but had lower OOD accuracy by `0.99` points at the default argmax threshold. Report both metrics and do not cherry-pick a mode; primary OOD accuracy and supporting ROC-AUC give different conclusions.
- Decision status remains open pending final OOD-test evaluation. Current evidence supports a nuanced interpretation: prompts are active and materially change features; shared prompts improve source-domain metrics and OOD ranking, while prompt-disabled inference currently has the stronger OOD accuracy at the default threshold. No mode should be selected from a single metric or from OOD-test results after the fact.
- Corrected future SSL implementation for hospital-prompt dropout: `run_ssl_smoke.py` now samples one deterministic per-image keep/drop mask (default drop probability `0.5`), reuses it across all eight views and both student/teacher branches, and `PromptedDINOv3` groups mixed batches so dropped samples truly omit hospital tokens rather than receiving zero placeholders. Focused/full suite passes 45 tests. This correction does not alter the completed epoch-20 checkpoint or its reported results; a new training run would be required to study dropout.
- Final frozen OOD-test evaluations completed with `--include-ood-test`, seed `123`, and identical probe configuration. Shared prompts: ID accuracy `0.88248` / ROC-AUC `0.93422`, OOD-val accuracy `0.81461` / ROC-AUC `0.89909`, OOD-test accuracy `0.83922` / ROC-AUC `0.90489`. Disabled control: ID accuracy `0.88263` / ROC-AUC `0.94074`, OOD-val accuracy `0.80283` / ROC-AUC `0.89225`, OOD-test accuracy `0.85352` / ROC-AUC `0.92973`. On the final test, disabled inference exceeded shared prompts by `1.43` accuracy points and `2.48` ROC-AUC points; this is the final reported comparison under the frozen protocol.
- Phase 7 real-data smoke completed on BigPupil GPU 1 for 100 optimizer steps using 128 source-training samples, batch size 2 with accumulation 8, two global plus six local views, shared-plus-hospital prompts, and a frozen backbone. Loss remained finite (about `9.00`) and a local resumable checkpoint was written; no validation or OOD-test samples were used.
- BigPupil single-GPU CUDA remains usable, but three-GPU NCCL initialization failed on 2026-12-04 because `nvmlInit_v2()` reports a driver/library version mismatch (`NVML library version: 595.112`). Multi-GPU training is blocked by host driver state until repaired/rebooted; this is not yet evidence of a DDP/model failure.
- The epoch-1 single-GPU checkpoints `output/ssl_full/checkpoints/{epoch_001,latest}.pt` exist, but were written before projection-head fields were added: keys include student/teacher wrappers, loss, optimizer, and RNG state, while `student_head` and `teacher_head` are absent. They must not be treated as exact SSL-resume checkpoints.
- Throughput benchmark on BigPupil GPU 1: batching four/eight views with CUDA autocast increased throughput from `3.925` to about `8.9` microbatches/s; chunk 8 fits but provides no meaningful gain over chunk 4. Estimated full source-training epoch at batch 2 is about 4.7–4.8 hours.
- Corrected checkpoint smoke validation passed on BigPupil: format version `2` contains both `student_head` and `teacher_head`, with epoch `1` and step `10` recorded.
- Batch-size benchmark on BigPupil GPU 1: batch 4/accumulation 4 reached `9.51` microbatches/s; batch 8/accumulation 2 reached `6.86` microbatches/s but the highest image throughput, while preserving effective batch size 16. Batch 8 fits with AMP and view chunk 8 and is the selected single-GPU configuration.
- Final audited preflight passed on BigPupil GPU 1 with batch 8, accumulation 2, view chunk 8, AMP, and four workers: 10 optimizer steps completed with finite loss and a corrected format-2 checkpoint written to `output/preflight_final/checkpoints/latest.pt`.
- Post-audit fixes on 2026-12-04: AMP now uses float32 DINO logits/loss math plus GradScaler state in checkpoints, and teacher EMA does not advance when an overflowed step is skipped. Augmentations now use a reproducible epoch-dependent seed instead of repeating identical crops every epoch; the earlier static-augmentation checkpoint should not be mixed silently with this corrected run.
- Mid-epoch recovery support was added on 2026-12-04: `run_ssl_smoke.py` now writes `latest.pt` every configurable optimizer-step interval (default 1,000), stores the epoch/microstep position, and skips consumed deterministic batches on resume. Recovery is exact at checkpointed optimizer boundaries; an interruption can lose only the interval since the previous save.
- Pre-smoke audit for the separate last-two-block experiment completed on 2026-12-06. The code path freezes the first ten blocks and final norm, trains only prompts/SSL head plus blocks 11-12, updates teacher blocks by EMA, keeps shared prompts always present, routes hospital banks strictly by source hospital, and reuses one per-image dropout mask across all views and branches. Added explicit rejection of unknown hospital IDs even when a hospital prompt is dropped, and resume checks now reject mismatched backbone mode/LR, dropout, batch size, accumulation, or dataset limit. Local regression suite passes 49 tests (4 skipped because the Mac lacks PyTorch); the PyTorch-host suite and 10-step CUDA smoke remain required before full training.
- BigPupil validation gate passed on 2026-12-06: the `last_two` plus 0.5 hospital-prompt-dropout CUDA smoke completed 10 optimizer steps on GPU 3 with finite loss (`9.013428`) and wrote `output/ssl_last2_dropout_smoke/checkpoints/latest.pt`. The complete PyTorch-host regression suite passed all 49 tests with no failures or skips.
- Probe reproducibility audit on 2026-12-06 found that optional OOD-test DataLoader creation could consume the global PyTorch RNG before linear-classifier initialization, making otherwise identical seed-123 probe runs differ. `run_prompt_probe.py` now reseeds immediately after feature extraction and before fitting the classifier; local suite passes 50 tests (4 skipped without PyTorch). Existing final shared/disabled logs remain valid as recorded runs, but should not be compared against each other across the pre-fix script without rerunning under the corrected protocol.
- Evaluation-recording policy confirmed on 2026-12-07: every future probe or evaluation must preserve its exact checkpoint, git commit, command/configuration, seed, prompt mode, dataset splits, metrics, and concise interpretation in project records. Validation results are to be recorded before any OOD-test evaluation or model-selection decision.
- New last-two/dropout shared-prompt validation probe completed on BigPupil on 2026-12-07 using `output/ssl_last2_dropout_20/checkpoints/latest.pt`, resolution 96, batch size 64, four workers, 20-epoch linear probe, seed 123, and source-train fitting with source-ID-validation/OOD-validation evaluation. Metrics: ID accuracy `0.894636` / ROC-AUC `0.956369`; OOD-validation accuracy `0.823716` / ROC-AUC `0.919069`. OOD test was not accessed. Relative to the earlier frozen final shared run (`0.882479` ID / `0.814606` OOD-val; AUC `0.934218` / `0.899092`), this exploratory configuration improved ID accuracy by `1.22` points and OOD-validation accuracy by `0.91` points, with AUC gains of `2.21` and `1.997` points respectively. A new last-two/dropout disabled control is still required for a controlled attribution; the exact remote git commit for this run should be recorded from `git rev-parse --short HEAD`.
- Matching last-two/dropout disabled-control probe completed on BigPupil at commit `bc05710` with the same checkpoint, seed, probe, and validation splits. Metrics: ID accuracy `0.889303` / ROC-AUC `0.954718`; OOD-validation accuracy `0.824547` / ROC-AUC `0.918487`. Relative to shared prompts, disabled inference is `0.009` points higher on OOD-validation accuracy, while shared prompts are `0.53` points higher on ID accuracy; ROC-AUC differences are small (shared +`0.165` ID points and +`0.058` OOD points). Under the corrected last-two protocol, shared versus disabled performance is therefore effectively tied, with no clear prompt-attributable OOD-validation gain. OOD test remains unaccessed for this new checkpoint.
- New last-two/dropout shared-prompt OOD-test evaluation completed on 2026-12-07 using the epoch-20 checkpoint, seed 123, 20-epoch source-train linear probe, and the same 96-resolution/batch-64 protocol. Metrics: ID accuracy `0.894636` / ROC-AUC `0.956369`; OOD-validation accuracy `0.823716` / ROC-AUC `0.919069`; OOD-test accuracy `0.850954` / ROC-AUC `0.876910`. The exact remote commit was not included in the pasted output and should be captured with `git rev-parse --short HEAD`.
- Matched last-two/dropout disabled-control OOD-test evaluation completed on 2026-12-07 with the same checkpoint, seed, probe, and splits. Metrics: ID accuracy `0.889303` / ROC-AUC `0.954718`; OOD-validation accuracy `0.824547` / ROC-AUC `0.918487`; OOD-test accuracy `0.852259` / ROC-AUC `0.891564`. Relative to shared prompts, disabled inference is slightly higher on OOD-test accuracy by `0.13` points and higher on OOD-test ROC-AUC by `1.465` points; shared prompts are higher on ID accuracy by `0.53` points and nearly tied on OOD validation. The controlled final-test conclusion is that shared prompts do not improve unseen-hospital performance in this run, despite materially improving ID performance. Exact remote commit for this run was not included in the pasted output and should be captured separately.
- Corrected frozen-backbone shared-prompt evaluation completed on 2026-12-07 using `output/ssl_final_20/checkpoints/latest.pt`, seed 123, 20-epoch source-train linear probe, batch 64, resolution 96, and all validation/test splits. Metrics: ID accuracy `0.872199` / ROC-AUC `0.945352`; OOD-validation accuracy `0.810251` / ROC-AUC `0.907703`; OOD-test accuracy `0.839431` / ROC-AUC `0.899707`. This is the corrected evaluator result for the original fully frozen-backbone experiment; the matching disabled control is still required for a controlled before/after comparison.
- Corrected frozen-backbone disabled-control evaluation completed on 2026-12-07 with the same checkpoint, seed, probe, and splits. Metrics: ID accuracy `0.874732` / ROC-AUC `0.949099`; OOD-validation accuracy `0.806326` / ROC-AUC `0.904319`; OOD-test accuracy `0.857091` / ROC-AUC `0.933116`. Within the original frozen experiment, disabled inference beats shared prompts on OOD-test accuracy by `1.766` points and ROC-AUC by `3.341` points; shared prompts are slightly higher on OOD-validation accuracy by `0.392` points. This confirms that prompt retention did not improve final unseen-hospital performance in the frozen configuration.
- Consolidated corrected comparison across experiments on 2026-12-08: frozen shared=`(ID acc/AUC 0.872199/0.945352, OOD-val 0.810251/0.907703, OOD-test 0.839431/0.899707)`; frozen disabled=`(0.874732/0.949099, 0.806326/0.904319, 0.857091/0.933116)`; last-two+dropout shared=`(0.894636/0.956369, 0.823716/0.919069, 0.850954/0.876910)`; last-two+dropout disabled=`(0.889303/0.954718, 0.824547/0.918487, 0.852259/0.891564)`. All use the corrected probe protocol, seed 123, 20-epoch source-train linear probe, and identical splits. Insights: last-two adaptation raises ID accuracy by 2.24 points (shared) and 1.46 points (disabled), and raises OOD-validation accuracy by 1.35 and 1.82 points respectively, but its OOD-test AUC falls by 2.28 points (shared) and 4.15 points (disabled) relative to the corresponding frozen modes. Frozen-disabled is the strongest final OOD-test result (85.71% accuracy, AUC 0.9331); last-two-disabled is next (85.23%, 0.8916). Shared prompts improve ID performance but do not improve final OOD-test generalization in either experiment. OOD-validation gains do not transfer reliably to OOD-test, suggesting validation/test hospital shift or adaptation over-specialization. The last-two run combines backbone unfreezing with hospital-prompt dropout, so this evidence does not isolate either component's causal effect.
- Added an explicit `run_prompt_probe.py --resolution 128 --select-best-on-ood-val` protocol on 2026-12-08 to match the friend's reported configuration. The probe now selects the linear-classifier epoch using OOD-validation accuracy, then extracts/evaluates OOD-test features only after selection. This is a separate protocol from the fixed-final-epoch 96x96 results and must be labeled accordingly.
- Friend-matched frozen prompt-disabled run completed on BigPupil on 2026-12-08 with resolution 128, seed 123, 20 probe epochs, OOD-validation-accuracy selection, and official OOD-test hospital 2. The selected probe epoch was 5. Metrics: ID accuracy `0.799493` / ROC-AUC `0.890653`; OOD-validation accuracy `0.831395` / ROC-AUC `0.860096`; OOD-test accuracy `0.745961` / ROC-AUC `0.825879`. Despite higher OOD-validation accuracy than the 96x96 fixed-final run, OOD-test performance was substantially lower (96x96 frozen-disabled: `0.857091` accuracy / `0.933116` AUC). This shows strong validation-to-test mismatch for this protocol and does not reproduce the friend's 93.35% result; exact preprocessing, probe implementation, checkpoint, and selection details still require direct comparison.
- Resolution-only frozen prompt-disabled run completed on 2026-12-08 at 128x128 with the final 20-epoch probe state (no OOD-validation selection). Metrics: ID accuracy `0.876788` / ROC-AUC `0.953867`; OOD-validation accuracy `0.814291` / ROC-AUC `0.912403`; OOD-test accuracy `0.850801` / ROC-AUC `0.944858`. Compared with our 96x96 frozen-disabled result, 128x128 improves ID accuracy by `0.206` points, OOD-validation accuracy by `0.796` points, and OOD-test ROC-AUC by `1.174` points, but lowers OOD-test accuracy by `0.629` points. It still does not reproduce the friend's 93.35% accuracy, so resolution alone is not the explanation.
