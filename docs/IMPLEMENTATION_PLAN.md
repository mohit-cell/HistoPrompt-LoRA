# Incremental Implementation Plan

**Status:** Draft for user review

**Execution branch:** `vineeth-dev-v1` only

**Current phase:** Design review - no implementation authorized

## 1. Execution Contract

This project will not be implemented in one pass. Only one approved phase may be active at a time.

Every implementation phase follows:

1. **Review:** Confirm phase scope, interfaces, non-goals, and acceptance criteria.
2. **Red:** Add the smallest meaningful failing test or validation check.
3. **Green:** Implement the minimum behavior needed to pass.
4. **Refactor:** Improve structure without expanding scope or changing behavior.
5. **Verify:** Run focused tests, the accumulated regression suite, and relevant static checks.
6. **Evidence:** Record commands, results, limitations, and material decisions.
7. **Approval gate:** Stop and request user review. Do not begin the next phase automatically.

If a phase reveals that the architecture is wrong, update `docs/DESIGN.md` and this plan for review before continuing.

## 2. Global Definition of Done

A phase is complete only when:

- Its stated behavior exists and no unapproved adjacent behavior was added.
- Focused tests pass.
- All previously passing tests still pass.
- Formatting and configured static checks pass.
- Public interfaces have type hints and useful docstrings.
- Non-obvious tensor shapes, invariants, and research choices have concise comments.
- Error paths provide actionable messages.
- No dataset, checkpoint, secret, cache, or large generated artifact is committed.
- Evidence and unresolved limitations are reported to the user.
- The user approves moving to the next phase.

## 3. Phase Overview

| Phase | Name | Primary deliverable | Gate |
| --- | --- | --- | --- |
| 0 | Design approval | Approved design and plan | User approval |
| 1 | Repository foundation | Installable/testable skeleton and quality tooling | Foundation checks pass |
| 2 | Data contracts and synthetic pipeline | Label-safe, domain-aware batches | Unit/integration tests pass |
| 3 | Camelyon17-WILDS pipeline | Verified official splits and small real subset | Data audit passes |
| 4 | Pretrained E0 baseline | Reproducible frozen features and linear probe | Baseline smoke run passes |
| 5 | Backbone-only SSL E1 | Minimal tested teacher-student adaptation | Deterministic SSL smoke run passes |
| 6 | Shared prompts E2 | Standalone shared-prompt adaptation | Prompt contract tests and smoke run pass |
| 7 | Domain prompts E3 | Mixed-domain prompt routing | Routing and transfer tests pass |
| 8 | LoRA contract and E4 integration | LoRA-only mode using shared infrastructure | LoRA owner handoff tests pass |
| 9 | Combined E5 integration | Prompt-plus-LoRA composition | Standalone regressions and combined smoke pass |
| 10 | Controlled experiments | Selected ablations and validation results | Results audit passes |
| 11 | Final evaluation and report | Frozen final OOD evaluation and report evidence | Reproducibility review passes |

## 4. Phase 0 - Design Approval

### Objective

Agree on project scope, component boundaries, phase order, quality gates, and unresolved design choices before code is introduced.

### Deliverables

- `docs/DESIGN.md`
- `docs/IMPLEMENTATION_PLAN.md`
- Updated `AGENTS.md`
- Updated `PROJECT_CONTEXT.md`

### Non-goals

- No package skeleton.
- No dependencies.
- No dataset download.
- No model code.
- No tests or training runs.

### Acceptance criteria

- The user has reviewed the documents.
- Requested revisions are incorporated.
- The user explicitly authorizes Phase 1.

### Stop condition

Stop after publishing the planning documents. Do not begin Phase 1.

## 5. Phase 1 - Repository Foundation

### Objective

Create the smallest installable and testable Python/PyTorch project foundation.

### Planned decisions

- Supported Python and PyTorch versions.
- Packaging and dependency-management format.
- Configuration library or typed configuration approach.
- Test runner, formatter, linter, and optional type checker.
- CI scope appropriate to the repository.

### Planned implementation

- Create only the agreed package and test skeleton.
- Add one import/version test and one configuration-validation test.
- Add documented local commands for setup and verification.
- Add no dataset or model implementation.

### Verification

- Clean environment installation succeeds.
- Package import succeeds.
- Test runner discovers and passes foundation tests.
- Formatting/static checks succeed.

### Gate

User reviews the structure and tooling before data code begins.

## 6. Phase 2 - Data Contracts and Synthetic Pipeline

### Objective

Define and test the raw-sample, SSL-batch, and evaluation-batch contracts without requiring external data.

### Planned implementation

- Typed sample and batch structures.
- Synthetic multi-domain dataset fixture.
- SSL view builder that excludes labels.
- Evaluation batch builder that preserves labels.
- Reproducible worker seeding and basic DataLoader construction.

### Required tests

- Shapes and dtypes are validated.
- SSL batches contain no tumor-label field.
- Evaluation batches contain labels.
- Domain IDs and sample IDs survive batching.
- Mixed-domain batches are supported.
- Invalid/missing metadata fails clearly.
- Fixed seeds reproduce synthetic batches.

### Gate

All data-contract unit and integration tests pass without downloading Camelyon17.

## 7. Phase 3 - Camelyon17-WILDS Pipeline

### Objective

Implement the real dataset adapter and prove that official splits and metadata are handled correctly.

### Prerequisites

- Cluster access works.
- Dataset location is approved after checking the CVLab dataset registry.
- Phase 2 contracts are stable.

### Planned implementation

- WILDS-backed Camelyon17 adapter.
- Training and deterministic evaluation transforms.
- Configurable native/resized input path.
- Optional domain-aware sampler behind a separate policy.
- Dataset audit command/report.

### Required tests and checks

- Adapter tests against a minimal fixture or mocked WILDS interface.
- Official split sizes and domain counts are reported.
- Split overlap check passes.
- Sample decoding and normalization checks pass.
- Labels are absent from SSL batches.
- Augmented views are visually inspected on a small approved subset.
- DataLoader RAM and throughput are measured before a full run.

### Gate

User reviews the data audit and sample augmentations before model integration.

## 8. Phase 4 - Pretrained E0 Baseline

### Objective

Load the selected pretrained backbone, freeze it, extract reproducible features, and run the first linear-probe baseline.

### Planned implementation

- Backbone protocol and one concrete adapter.
- Checkpoint provenance and verification.
- Named representation output.
- Frozen feature extraction and cache metadata.
- Linear probe and metrics.

### Required tests

- Backbone output shapes are correct.
- All backbone parameters are frozen.
- Repeated deterministic extraction matches.
- Feature cache rejects incompatible configurations.
- Metrics match known toy examples.
- A tiny subset probe completes and reloads successfully.

### Gate

Record the first valid ID/OOD validation baseline and review preprocessing, metrics, and runtime before any self-supervised adaptation.

## 9. Phase 5 - Backbone-Only SSL E1

### Objective

Establish the smallest correct teacher-student self-supervised adaptation without prompts or LoRA.

### Planned implementation

- Replaceable SSL objective contract.
- Student/teacher construction.
- EMA updater.
- Explicit trainable-block selection.
- Optimizer groups, training step, checkpoint save/resume.

### Required tests

- Teacher receives no gradients.
- EMA numerical update matches a toy calculation.
- Only approved student parameters change.
- Labels cannot reach the SSL objective.
- Save/resume produces equivalent next-step behavior.
- Deterministic smoke run has finite loss and expected gradients.

### Gate

E1 must complete on a small subset and be evaluated through the same probe pipeline as E0 before prompt work is connected to training.

## 10. Phase 6 - Shared Prompts E2

### Objective

Implement the smallest prompt-only strategy: a shared prompt bank inserted at one approved backbone boundary.

### Planned implementation

- Prompt strategy protocol.
- Disabled and shared modes.
- Backbone-specific insertion adapter.
- Prompt-aware feature output and stripped inference.

### Required tests

- Prompt initialization and parameter registration are correct.
- Token count, placement, and output shapes are correct.
- Patch positional semantics are preserved.
- Disabled mode matches the unmodified backbone within tolerance.
- Only approved prompts/backbone blocks receive gradients.
- Strict stripped mode contains no prompt contribution.
- A small E2 smoke run and probe complete.

### Gate

Compare E2 with matched E1 on validation data. Review correctness and evidence before introducing domain-conditioned prompts.

## 11. Phase 7 - Domain Prompts E3

### Objective

Add source-domain prompt banks and correct per-sample routing while preserving shared-prompt behavior.

### Planned implementation

- Shared-plus-domain prompt mode.
- Vectorized mixed-domain routing.
- Unknown-domain inference policy.
- Domain-prompt removal and optional domain-module dropout.

### Required tests

- Each sample selects the correct domain bank.
- Mixed-domain batches behave identically to individually routed samples.
- Only selected domain banks receive gradients.
- Unknown domains fail or fall back exactly as configured.
- Strict stripped and shared-only evaluation modes work.
- Shared-only E2 regression remains green.

### Gate

Compare E3 with matched E2/E1 validation runs and decide whether domain prompts merit further tuning.

## 12. Phase 8 - LoRA Contract and E4 Integration

### Objective

Integrate Mohit's independently tested LoRA implementation through the agreed shared contract without coupling it to prompt internals.

### Required handoff evidence

- Supported target modules and rank/scaling configuration.
- Enable/disable equivalence test.
- Parameter-count and gradient-selection tests.
- Checkpoint round-trip test.
- LoRA-only smoke configuration and result.

### Integration tests

- Shared trainer runs LoRA-only mode.
- Prompt modules remain absent in E4.
- Disabling LoRA restores baseline behavior within tolerance.
- Existing E0-E3 tests remain green.

### Gate

Both owners review the shared interface before combined composition.

## 13. Phase 9 - Combined Prompt and LoRA E5

### Objective

Compose approved prompt and LoRA strategies without changing their standalone semantics.

### Required tests

- Both modules receive only intended gradients.
- Disabling either module reproduces its standalone configuration.
- Combined checkpoint save/resume works.
- Strict stripped inference removes both contributions.
- E0-E4 regression suite remains green.
- Combined smoke run remains finite and within the memory budget.

### Gate

Only proceed to larger experiments if the combined mode is correct and shows a plausible validation benefit or answers a required research question.

## 14. Phase 10 - Controlled Experiments

### Objective

Run only the ablations needed to choose a final configuration and support conclusions.

### Promotion order

1. Short subset screening.
2. Full validation run for promising configurations.
3. Repeated seeds for finalists.
4. Freeze the final selection before final OOD testing.

### Candidate prompt ablations

- Shared versus shared-plus-domain prompts.
- Prompt count.
- Insertion depth.
- Native 96x96 versus approved resized inputs.
- Domain-module dropout.
- Number of trainable backbone blocks.

### Evidence requirements

- Resolved configuration and commit hash.
- Seed, dataset split, and checkpoint provenance.
- OOD validation accuracy and ROC-AUC.
- ID accuracy and generalization gap.
- Parameter counts, peak memory, throughput, and GPU time.
- Failure notes and negative results.

### Gate

User approves the frozen final configuration and final-test execution.

## 15. Phase 11 - Final Evaluation and Report

### Objective

Execute the final untouched OOD test evaluation once and assemble reproducible evidence.

### Required outputs

- Final E0-E5 comparison for approved configurations.
- Strict backbone-only results.
- Any shared-module or optional adapted-inference results reported separately.
- Multiple-seed summary where feasible.
- Accuracy, ROC-AUC, generalization gap, parameters, memory, and compute.
- Method, ablation, limitations, and negative-result documentation.
- Reproduction commands and environment information.

### Gate

Independent review confirms that reported results trace to saved configurations, checkpoints, logs, and the correct splits.

## 16. Current Review Questions

Before authorizing Phase 1, confirm or revise:

1. Is this phase order appropriately small and reviewable?
2. Should shared prompts be completed before any domain-specific prompt code, as proposed?
3. Should initial project tooling target Conda, `venv`/pip, or another environment approach compatible with CVLab?
4. Should DINOv3 ViT-S/16 remain the first baseline pending checkpoint access?
5. Do both contributors agree that data, backbone, trainer, evaluator, configuration, and checkpointing are shared ownership areas?
6. Who is allowed to run the final OOD test, and how will accidental early access be prevented?
7. What minimum evidence should be included in each code-review handoff?
