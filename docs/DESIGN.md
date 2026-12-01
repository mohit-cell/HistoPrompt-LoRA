# HistoPrompt-LoRA System Design

**Status:** Draft for user review

**Planning branch:** `vineeth-dev-v1`

**Implementation status:** Not started

## 1. Purpose

This document defines the proposed architecture for studying whether parameter-efficient, domain-aware adaptation improves self-supervised vision representations under hospital distribution shift.

The assignment requires a vision transformer using prompts, LoRA, or both in a self-supervised setting and an evaluation of the resulting backbone without those adaptation modules. The reference proposal suggests one implementation, but the project may change any technical choice when controlled validation evidence supports a more accurate or reliable approach.

The design prioritizes:

1. OOD classification accuracy on unseen hospitals.
2. Scientifically valid comparisons without data leakage.
3. Independent prompt-only, LoRA-only, and combined configurations.
4. Incremental implementation with tests at every boundary.
5. Code that is easy to review, extend, and reproduce.

## 2. Scope

### 2.1 In scope

- Camelyon17-WILDS ingestion using official splits and hospital metadata.
- A pretrained vision-transformer backbone behind a replaceable interface.
- A frozen-backbone downstream baseline.
- Self-supervised adaptation without tumor labels.
- Shared and domain-conditioned visual prompt strategies.
- LoRA strategies implemented independently by the LoRA workstream.
- Explicitly composable prompt-plus-LoRA adaptation.
- Backbone-only evaluation with all prompts and LoRA disabled or removed.
- Shared-module evaluation when the module does not require unseen-domain identity.
- Controlled ablations, reproducible configuration, checkpointing, and metrics.

### 2.2 Out of scope for the first implementation

- Training a foundation model from scratch.
- Whole-slide-image processing; the selected dataset contains image patches.
- Clinical deployment or claims of clinical validity.
- Tuning on the final OOD test split.
- Building every proposed experiment before the preceding baseline is verified.
- Distributed or multi-GPU optimization before single-device correctness is established.

## 3. Expected Outcomes

The project should produce:

- A reproducible pretrained-backbone baseline.
- A reproducible backbone-only self-supervised adaptation baseline.
- Prompt-only experiments owned by the prompt workstream.
- LoRA-only experiments owned by the LoRA workstream.
- Combined experiments after both standalone paths pass their contracts.
- Strict inference results with all adaptation modules absent.
- OOD accuracy as the primary result, supported by ROC-AUC, ID accuracy, the ID-to-OOD gap, variability across seeds, parameter counts, throughput, memory, and GPU time.
- Ablations that support causal claims about each component.

Success is not defined as reproducing the proposal. Success is a defensible implementation and evaluation that identifies the most accurate approach within the available compute budget.

## 4. Architectural Principles

### 4.1 Separation of responsibilities

- Dataset adapters expose samples and official metadata; they do not choose models.
- Transform policies create training or evaluation views; they do not read labels for self-supervision.
- Backbone adapters expose features and insertion points; they do not own experiment policy.
- Prompt and LoRA strategies modify representations through narrow interfaces.
- Trainers coordinate optimization; losses compute objectives; evaluators compute metrics.
- Configurations describe experiments without embedding conditional research logic in scripts.

### 4.2 Dependency direction

High-level training and evaluation code depends on stable project protocols, not on DINOv3, WILDS, or a particular prompt/LoRA implementation. Framework-specific adapters implement those protocols.

### 4.3 Composition over branching

Prompt-only, LoRA-only, combined, and disabled modes should be assembled through configuration and injected components. They must not require separate copies of the backbone or trainer.

### 4.4 Testability

Every boundary must support small synthetic inputs so correctness can be tested without downloading Camelyon17 or requiring a GPU.

## 5. Proposed System Flow

```mermaid
flowchart LR
    A[Official Camelyon17 split] --> B[Dataset adapter]
    B --> C[Transform policy]
    C --> D[Typed batch: views, domain ID, sample ID]
    D --> E[Student representation model]
    D --> F[EMA teacher representation model]
    P[Prompt strategy] --> E
    P --> F
    L[LoRA strategy] --> E
    L --> F
    E --> G[SSL head and loss]
    F --> G
    G --> H[Optimizer and EMA update]
    H --> I[Versioned checkpoint]
    I --> J[Frozen representation evaluator]
    J --> K[Linear probe and ID/OOD metrics]
```

The linear-probe path receives labels. The self-supervised loss path must not receive or inspect tumor labels.

## 6. Proposed Repository Structure

This is a target structure, not an instruction to create every file in the first implementation phase.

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
    sampling.py
  models/
    contracts.py
    backbones/
    prompts/
    lora/
    representation.py
  ssl/
    contracts.py
    losses/
    teacher.py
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

Package and tool choices remain an implementation-phase decision. The structure expresses ownership boundaries, not a mandate to create empty abstractions.

## 7. Core Data Contracts

Contracts should use explicit, typed structures and document tensor shapes.

### 7.1 Raw sample

```text
Sample
  image: RGB image or decoded tensor
  label: optional tumor label
  domain_id: official hospital identifier
  sample_id: stable dataset identifier
  split: official split name
```

The dataset adapter may expose `label`, but the self-supervised batch builder must drop it before invoking the representation model or SSL objective.

### 7.2 Self-supervised batch

```text
SSLBatch
  views: sequence of tensors [batch, channels, height, width]
  domain_ids: integer tensor [batch]
  sample_ids: stable identifiers
```

### 7.3 Evaluation batch

```text
EvaluationBatch
  images: tensor [batch, channels, height, width]
  labels: integer tensor [batch]
  domain_ids: integer tensor [batch]
  sample_ids: stable identifiers
```

Runtime validation should reject missing domain IDs for domain-conditioned training and reject unknown-domain routing unless the selected inference policy explicitly defines a fallback.

## 8. Model Composition

### 8.1 Backbone adapter

The backbone adapter should expose:

- Model metadata: embedding dimension, patch size, block count, token conventions, and positional-encoding behavior.
- A standard forward path for feature extraction.
- A controlled insertion boundary for prompts.
- A controlled selection mechanism for LoRA target layers/projections.
- Parameter-group inspection for freezing and optimizer construction.
- An output object that names CLS, patch, register, prompt, and pooled features instead of relying on positional tuple conventions.

The initial candidate is DINOv3 ViT-S/16, but the interface must not assume that it will remain the best backbone.

### 8.2 Prompt strategy

Prompt work is owned by Sai Vineeth Kotha. The prompt strategy should be responsible only for creating, selecting, inserting, and removing prompt tokens.

Required initial modes:

- `disabled`: no prompt parameters or prompt tokens participate.
- `shared`: every source domain uses the same prompt bank.
- `shared_and_domain`: each sample uses shared prompts and a bank selected by its official domain ID.

Provisional first design:

- Insert prompts once before the final two transformer blocks.
- Allow prompt counts and insertion depth to be configured.
- Preserve patch-token spatial positional semantics.
- Treat prompts as non-spatial tokens.
- Propagate inserted prompts through the remaining blocks instead of reinserting fresh tokens at every layer.

These choices must be validated against the selected backbone implementation before being approved for implementation.

The prompt interface must support mixed-domain batches without assuming that every sample shares one domain ID.

### 8.3 LoRA strategy

LoRA work is owned by Mohit Krishna Arumalla. The shared contract should allow LoRA to be disabled, shared, or domain-conditioned and should identify target blocks and projections through configuration rather than hard-coded module names.

The provisional reference setting is rank 8 on query and value projections in the final two blocks. It is not fixed.

### 8.4 Representation model

The representation model composes:

- One backbone adapter.
- Zero or one prompt strategy.
- Zero or one LoRA strategy.
- A feature-selection policy.

It must provide explicit adaptation modes so experiments cannot silently leave a component enabled. At minimum:

- `backbone_only`
- `shared_prompt`
- `shared_domain_prompt`
- `lora`
- `prompt_lora`

Evaluation must additionally support a strict stripped mode that proves the forward path contains no active prompt or LoRA contribution.

## 9. Self-Supervised Training Design

The first objective candidate is DINO-style teacher-student self-distillation because it aligns with the proposed pretrained backbone. It remains replaceable.

Student responsibilities:

- Process augmented source views.
- Receive gradients through the approved parameter set only.

Teacher responsibilities:

- Match the student's architecture for the active experiment unless an asymmetric design is explicitly approved.
- Receive no optimizer gradients.
- Update approved parameters using EMA.

Training checks must verify:

- Tumor labels cannot reach the objective.
- Student and teacher view routing is correct.
- Teacher parameters have no gradients.
- EMA updates exactly the intended parameters.
- Frozen parameters remain unchanged.
- Domain-conditioned parameters receive gradients only from their selected samples.
- Loss remains finite on a deterministic smoke batch.

Centering, temperatures, crop/view counts, EMA momentum, and schedules remain configuration decisions to be validated on small runs.

## 10. Evaluation Design

### 10.1 Model-selection boundary

- Train self-supervised representations only on the official source training split.
- Use labeled source data for the downstream probe according to a documented split protocol.
- Use validation data for model and hyperparameter selection.
- Do not inspect final OOD test metrics until the selected configuration is frozen.

### 10.2 Required inference modes

1. **Strict backbone-only:** all prompt and LoRA contributions are absent.
2. **Transferable shared modules:** shared prompts or shared LoRA may remain only when they require no unseen-domain identity.
3. **Optional adapted inference:** any additional test-time strategy must be reported separately and cannot replace strict evaluation.

### 10.3 Controlled experiment matrix

| ID | Adaptation | Purpose |
| --- | --- | --- |
| E0 | Pretrained backbone, no SSL adaptation | Establish pretrained baseline |
| E1 | Backbone-only SSL adaptation | Measure benefit of domain-data adaptation |
| E2 | E1 plus shared prompts | Isolate shared prompting |
| E3 | E2 plus domain prompts | Isolate domain-conditioned prompting |
| E4 | Approved LoRA-only configuration | Isolate LoRA independently |
| E5 | Approved prompt plus LoRA configuration | Test interaction after standalone validation |

Matched comparisons must use the same data, steps, transforms, optimizer budget, and probe protocol unless the changed factor is explicitly the subject of the experiment.

## 11. Configuration and Reproducibility

Every run should resolve to a serializable configuration containing:

- Dataset location, split, sampling, and transform policy.
- Backbone identifier and checkpoint provenance.
- Prompt and LoRA modes and hyperparameters.
- Trainable block and parameter selection.
- Objective and teacher schedules.
- Optimizer, scheduler, precision, batch, and accumulation settings.
- Seed and deterministic settings.
- Evaluation feature and probe settings.
- Output directory and run identifier.

Checkpoints should include model states, optimizer/scheduler states when resumable, EMA state, resolved configuration, epoch/step, seed, and version metadata. Dataset files and secrets must never be embedded.

## 12. Testing Strategy

### 12.1 Unit tests

- Typed batch validation and label isolation.
- Domain-to-prompt/LoRA routing, including mixed-domain batches.
- Prompt token count, placement, removal, and output shapes.
- LoRA enable/disable behavior through the shared contract.
- Parameter freezing and optimizer-group construction.
- EMA updates and teacher gradient exclusion.
- Metrics on known toy examples.

### 12.2 Integration tests

- Synthetic dataset to DataLoader to representation to loss.
- Save/resume checkpoint equivalence.
- Prompt-only and LoRA-only modes using the same trainer.
- Strict stripped inference produces no active adaptation parameters.
- Tiny linear-probe pipeline with deterministic expected behavior.

### 12.3 Smoke tests

- Short CPU run on synthetic data.
- Short single-GPU run on a small real subset after cluster access is ready.
- Finite loss, non-zero intended gradients, stable memory, and successful checkpoint reload.

### 12.4 Experiment validation

- Split-integrity report.
- Dataset/domain/class summary.
- Repeated baseline with fixed seed.
- Multiple seeds for final important comparisons when compute permits.

No phase is complete until its focused tests and the existing regression suite pass.

## 13. Reviewability and Code Quality

- Use small modules with one reason to change.
- Define narrow protocols at real variation points rather than large base classes.
- Inject datasets, strategies, losses, and evaluators rather than constructing them inside trainers.
- Prefer composition to inheritance.
- Make tensor shapes and domain assumptions explicit in types, docstrings, and assertions.
- Comment research rationale and non-obvious invariants, not syntax.
- Raise actionable errors for invalid modes, missing metadata, unknown domains, incompatible checkpoints, and unsupported backbone insertion points.
- Keep experiment-specific branching in configuration/factories, not scattered through forward methods.
- Require formatting, static checks, unit tests, and relevant integration tests before phase approval.

## 14. Risks and Mitigations

| Risk | Consequence | Mitigation |
| --- | --- | --- |
| Final-test leakage | Invalid conclusions | Enforce split contracts and delay final-test execution |
| Domain modules memorize hospitals | Poor unseen-domain transfer | Strict stripped evaluation and domain-module dropout experiments |
| Prompts break positional behavior | Incorrect features | Backbone-specific insertion tests and token-shape assertions |
| Removed modules contain all useful adaptation | Backbone gains disappear | Measure strict versus shared-module modes throughout development |
| DataLoader stalls GPU | Wasted shared resources | Profile workers, storage locality, transforms, and utilization before full runs |
| Component code diverges | Difficult prompt/LoRA integration | Shared contracts, common trainer, standalone contract tests |
| Over-abstraction | Slow delivery and hard review | Introduce interfaces only for approved variation points |
| Too many experiments | Compute exhaustion | Stage experiments and promote only promising configurations |
| Incomplete reproducibility | Unreliable results | Resolved configs, seeds, environment capture, and checkpoint metadata |

## 15. Decisions Required Before Phase 1 Implementation

The user should review and approve or revise:

1. The proposed phase order in `docs/IMPLEMENTATION_PLAN.md`.
2. The target package structure and shared component boundaries.
3. The initial backbone choice and how its weights will be obtained.
4. The configuration/testing toolchain to adopt in the foundation phase.
5. The exact ownership boundary between shared representation code and prompt/LoRA modules.
6. Whether the prompt workstream begins with shared prompts only before domain-conditioned prompts.
7. The evaluation policy for when final OOD test access is allowed.

No application implementation should begin until the design and the first phase are approved.
