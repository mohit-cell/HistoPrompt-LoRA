# Project Instructions

## Purpose

Build and evaluate a high-accuracy, domain-generalizable computer-vision system for histopathology using self-supervised adaptation of a pretrained vision transformer with parameter-efficient components such as visual prompts and LoRA.

The primary scientific objective is strong, reproducible performance on unseen hospital domains. Faithfulness to the submitted proposal is secondary to this objective.

## Sources of Truth

Read these sources before planning or implementing material changes:

1. `CV-Proj-Descrpn.png` - the assignment description and binding project goals.
2. `PROJECT_CONTEXT.md` - durable decisions, current hypotheses, constraints, and unresolved questions.
3. `docs/DESIGN.md` - the reviewed system design and component contracts.
4. `docs/IMPLEMENTATION_PLAN.md` - the approved incremental phases and test gates.
5. `cv_project (1).pdf` - a reference proposal, not a fixed implementation specification.
6. The current code, tests, experiment records, and user instructions.

When sources disagree, follow this priority:

1. The user's latest explicit instruction.
2. The assignment's required outcomes.
3. Reproducible experimental evidence.
4. `PROJECT_CONTEXT.md` decisions.
5. The proposal.

Never treat the proposal as a reason to preserve an underperforming design. Clearly record material departures and the evidence or rationale behind them.

## Non-Negotiable Scientific Requirements

- Use domain-shifted image data and evaluate generalization to unseen domains.
- Use a vision transformer with prompt tuning, LoRA, or both in a self-supervised learning setting.
- Include an evaluation of the learned backbone with prompt/LoRA modules disabled or removed.
- Keep tumor labels out of self-supervised adaptation. Labels may be used for downstream probes and evaluation only.
- Use official dataset splits and prevent train, validation, and test leakage.
- Never tune on the final OOD test split.
- Compare methods under controlled conditions whenever attributing an improvement to a component.
- Report negative results and uncertainty honestly; do not select or suppress results solely to support the proposal.

## Optimization Objective

Prioritize OOD predictive performance while preserving scientific validity. The primary target is OOD classification accuracy; also track ROC-AUC, ID accuracy, the ID-to-OOD generalization gap, variability across seeds, trainable parameters, memory, and training cost.

Changes intended to improve accuracy may include the backbone, self-supervised objective, prompt design, prompt location, LoRA placement/rank, augmentations, sampling, optimization, resolution, trainable layers, and evaluation protocol. Validate such changes through ablations rather than assumption.

## Development Order

1. Establish repository structure, configuration, reproducibility, and tests.
2. Build and validate the Camelyon17-WILDS data pipeline and official split handling.
3. Establish a pretrained-backbone linear-probe baseline before adaptation.
4. Implement the smallest reliable self-supervised adaptation baseline.
5. Add prompts and LoRA incrementally with focused unit and integration tests.
6. Run controlled ablations and scale only after smoke tests pass.
7. Preserve experiment configurations, seeds, metrics, checkpoints, and environment information needed to reproduce conclusions.

## Incremental Delivery Policy

- Work only on one approved phase from `docs/IMPLEMENTATION_PLAN.md` at a time.
- Do not implement a later phase early, even when doing so appears convenient.
- Start each phase with the smallest meaningful failing test or validation check.
- Implement only enough behavior to satisfy the approved phase, then refactor without changing behavior.
- Run the phase's focused tests and the broader regression suite before requesting approval to continue.
- Do not start the next phase until the current phase's acceptance criteria are satisfied, evidence is recorded, and the user approves continuation.
- If evidence invalidates the design, update the design and plan for review rather than forcing the implementation to match an obsolete plan.

## Collaboration Ownership

- Sai Vineeth Kotha owns the visual-prompt workstream.
- Mohit Krishna Arumalla owns the LoRA workstream.
- Both workstreams integrate in the shared repository `https://github.com/mohit-cell/HistoPrompt-LoRA.git`.
- Keep prompt and LoRA implementations modular so either can be enabled independently and the combined model does not require duplicated backbone or training code.
- Agree on shared interfaces for configuration, domain metadata, backbone block access, checkpoints, parameter selection, and evaluation before either workstream depends on the other's internals.
- Avoid editing another owner's active module without coordination. Shared training, data, evaluation, and configuration changes require review for compatibility with both workstreams.
- Every workstream must include focused tests and a standalone experiment mode before combined prompt-plus-LoRA experiments are treated as valid.

## Branch Policy

- All work performed for Sai Vineeth Kotha in this workspace must remain on `vineeth-dev-v1`.
- Do not commit or push directly to `main` or `mohit-dev-v1` unless the user explicitly changes this policy.
- Keep commits small, reviewable, and limited to one approved concern.
- Pull or fetch before publishing when the remote branch may have changed, and never rewrite shared history without explicit agreement.

## Engineering Rules

- Prefer configuration-driven experiments over hard-coded variants.
- Keep dataset, model, training, and evaluation components modular.
- Apply SOLID principles pragmatically: single responsibilities, extension through narrow interfaces, substitutable implementations, small consumer-specific interfaces, and dependency inversion at model/data/training boundaries.
- Avoid speculative abstractions. Introduce an interface only when it protects an identified variation point or enables isolated testing.
- Prefer explicit typed data contracts and dependency injection over hidden global state.
- Use descriptive names and small functions. Add concise comments or docstrings for non-obvious intent, invariants, tensor shapes, domain-routing behavior, and research rationale; do not narrate self-evident syntax.
- Keep public APIs documented and make errors actionable.
- Add tests for split integrity, domain routing, label isolation, parameter freezing, EMA behavior, prompt insertion/removal, LoRA enable/disable behavior, checkpoint restoration, and metric computation.
- Make hospital/domain identifiers explicit metadata; do not infer domains from labels or filenames when official metadata exists.
- Verify which parameters receive gradients for every experiment.
- Start with small subsets and short runs before consuming full GPU allocations.
- Measure DataLoader throughput and GPU utilization before long runs.
- Do not commit datasets, checkpoints, credentials, secrets, generated caches, or temporary render files.
- Do not download large assets, launch cluster training, or alter external systems without explicit user authorization. Repository documentation and approved work may be committed and pushed only to `vineeth-dev-v1` under the branch policy above.

## Durable Context

Update `PROJECT_CONTEXT.md` when a material user decision, architectural choice, experimental finding, constraint, or unresolved blocker would affect future work. Keep it concise and decision-oriented rather than using it as a transcript or progress log.

Never record passwords, access tokens, private keys, temporary credentials, or other secrets in repository files.
