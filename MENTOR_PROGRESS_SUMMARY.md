# HistoPrompt Progress Summary

## Objective

Adapt pretrained DINOv3 ViT-S/16 representations for Camelyon17-WILDS hospital-domain shift, using shared and hospital-specific visual prompts, and evaluate generalization to unseen hospitals.

## Data and protocol

- Dataset: Camelyon17-WILDS, 455,954 RGB 96×96 patches.
- SSL adaptation used only official `source_train` images; tumor labels were excluded.
- Source training: 302,436 images.
- ID validation: 33,560 images.
- OOD validation: 34,904 images.
- OOD test: 85,054 images.
- Backbone: pretrained DINOv3 ViT-S/16, 384-dimensional CLS feature.
- Prompts: four shared tokens plus four hospital-specific tokens for the selected source hospital.
- Prompt insertion: once before transformer blocks 11–12.
- Teacher/student SSL: two global teacher views and eight student views (two global + six local), DINO loss, EMA teacher.
- Downstream classifier: a single-layer `Linear(384, 2)` probe trained for 20 epochs on labeled `source_train` features. The backbone and prompts are frozen during probing.

## E0 baseline: original pretrained DINOv3

Before SSL adaptation, a frozen pretrained DINOv3 representation with no prompts achieved **87.68% ID-validation accuracy / 0.9274 ROC-AUC** and **77.54% OOD-validation accuracy / 0.8640 ROC-AUC**. OOD test was not used for E0 model selection.

## Experiment 1: Frozen backbone

During SSL, all DINOv3 backbone weights remained frozen. Shared and hospital-specific prompts plus the student projection head were trained.

| Inference mode | ID accuracy | ID ROC-AUC | OOD-val accuracy | OOD-val ROC-AUC | OOD-test accuracy | OOD-test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Shared prompts | 87.22% | 0.9454 | 81.03% | 0.9077 | 83.94% | 0.8997 |
| Prompt-disabled | 87.47% | 0.9491 | 80.63% | 0.9043 | **85.71%** | **0.9331** |

## Experiment 2: Last two blocks + hospital-prompt dropout

During SSL, blocks 11–12 were additionally trainable with learning rate `1e-5`. Shared prompts, strictly routed hospital-specific prompts, and the projection head were trained. Hospital-specific prompts were dropped with probability `0.5`; shared prompts were always retained. The first ten blocks remained frozen.

| Inference mode | ID accuracy | ID ROC-AUC | OOD-val accuracy | OOD-val ROC-AUC | OOD-test accuracy | OOD-test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Shared prompts | **89.46%** | **0.9564** | 82.37% | **0.9191** | 85.10% | 0.8769 |
| Prompt-disabled | 88.93% | 0.9547 | **82.45%** | 0.9185 | 85.23% | 0.8916 |

## Main findings

1. Updating the final two blocks improved ID accuracy and OOD-validation accuracy compared with the fully frozen experiment.
2. These validation gains did not translate into a clear final OOD-test improvement.
3. Prompt-disabled inference achieved the strongest final OOD-test result overall: **85.71% accuracy and 0.9331 ROC-AUC** in the frozen experiment.
4. Shared prompts improved source/ID performance, but did not improve unseen-hospital OOD-test performance in either experiment.
5. Accuracy and ROC-AUC can disagree: the last-two shared model reached 85.10% OOD-test accuracy but only 0.8769 ROC-AUC, indicating weaker ranking quality across thresholds.
6. The last-two experiment combines two changes—unfreezing blocks 11–12 and adding hospital-prompt dropout—so their individual effects are not isolated.

## Checkpoint and reproducibility status

- The last-two experiment completed 20 epochs and produced `epoch_001.pt` through `epoch_020.pt` plus `latest.pt`.
- Checkpoints were backed up locally on the Mac under `checkpoints/ssl_last2_dropout_20/`.
- All 20 checkpoint metadata checks passed, including prompt banks, final blocks, teacher/student heads, optimizer steps, and dropout configuration.
- The corrected probe evaluator uses seed `123` and reseeds immediately before linear-probe initialization.

## Cautions and next discussion points

- OOD-test results were accessed after validation; this must be disclosed in any report.
- The current evidence does not support claiming that shared prompts improve OOD generalization.
- The next useful analysis is precision/recall/F1 and confusion matrices, followed by documenting the final model choice and its limitations.
