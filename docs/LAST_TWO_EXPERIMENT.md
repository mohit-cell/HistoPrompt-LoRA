# Last-two-block experiment

Separate configuration approved after the completed frozen-backbone experiment.
Previous implementation is preserved at commit `03534e0`; completed checkpoint
backups remain under `checkpoints/ssl_final/`. Work stays on `vineeth-dev-v1`.

Select `--backbone-mode last_two --backbone-lr 1e-5
--hospital-prompt-dropout 0.5` with a new explicit output directory, such as
`output/ssl_last2_dropout/checkpoints/latest.pt`.

Only student blocks 11 and 12, prompts, and the projection head are optimized.
All other backbone parameters, including the final norm, remain frozen.
Teacher blocks 11 and 12 follow student blocks by EMA after successful updates.
Backbone modules remain in evaluation mode to avoid stochastic backbone dropout;
evaluation mode does not prevent gradients in the final two blocks.
Prompt/head LR remains 1e-3; AdamW weight decay remains 0.01, matching the existing
runner. No additional schedule is introduced.

Start from pretrained weights. Resume rejects differing backbone modes or dropout
probabilities. All checkpoints contain complete student/teacher states, optimizer,
scaler and experiment mode. The shared and disabled downstream paths can load
these states; disabled features no longer have to match the original backbone.

Acceptance gate: run `PYTHONPATH=src python -m unittest discover -s tests -v`
on a PyTorch host, then a 10-step CUDA smoke with the new mode and a separate output.
Full training is not launched by this implementation. Local tensor tests are
skipped if PyTorch is unavailable and must not be presented as runtime validation.

The previous OOD-test results have already been seen. Treat this configuration as
a follow-up exploratory experiment, select settings on validation only, and
disclose prior test exposure. Changes combine dropout and backbone adaptation;
they do not isolate either component's contribution.
