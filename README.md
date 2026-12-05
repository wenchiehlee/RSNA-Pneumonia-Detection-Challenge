# RSNA-Pneumonia-Detection-Challenge

Working space for RSNA-Pneumonia-Detection-Challenge.

> Status (2026-12-05): Reproducibility discussion and experiment plan only. No training, inference, checkpoint audit, or score validation was executed as part of this README update.

## 1. Objective and problem statement

**Primary objective:** establish a repeatable, auditable RSNA 2018 Pneumonia Detection experiment before pursuing the highest possible Kaggle score.

Discussion summary:
- We previously attempted training with the public first-place scripts, but our results did **not** match the published results. The prior run's exact logs, configuration, and scores have not yet been examined in this workspace.
- A complete training run takes approximately **24 hours** in the user's current setup. Avoid speculative full retraining.
- The leading hypothesis is a pretrained-weight or training/configuration mismatch; this is **not yet proven**.
- A high leaderboard score, an available script, and independently reproducible training are three different things.
- Preserve prior checkpoints and logs. First identify whether the discrepancy is in training, inference, the evaluation metric, or data/splits.

**Success criteria:**
1. Same fixed dataset/split and evaluation implementation produce repeatable scores with unchanged model checkpoints.
2. Original author's supplied checkpoint(s) reproduce expected inference behavior under a comparable evaluation protocol (subject to availability of test labels / leaderboard access).
3. A fully logged training run follows the documented environment, pretrained weights and checkpoint-selection logic.
4. Repeated runs quantify variance; do not demand bit-for-bit equal GPU weights or compare unlike validation/private-LB metrics.

## 2. Reference implementations

| Reference | Role | What is publicly documented | Limitation |
| --- | --- | --- | --- |
| [i-pan/kaggle-rsna18](https://github.com/i-pan/kaggle-rsna18) | **2018 first-place target** | `train.sh`, `prepare_data.sh`, `predict.sh`, `train_simple.sh`, pretrained/final weight package instructions | Multiple model families, older Python/CUDA stack, manual checkpoint selection |
| [alessonscap/rsna-challenge-2018](https://github.com/alessonscap/rsna-challenge-2018) | **Simpler reference baseline (10th place)** | Docker/virtualenv, RetinaNet/ResNet101, data processing, train/evaluate CLI and parameters | Easier to audit does **not** imply independently verified score reproduction |
| [Tatiana Gabruseva's RSNA project](https://github.com/tatigabru/kaggle-rsna) | Alternative research baseline | Published model/research materials | Must verify exact split, weights, metric and environment before comparison |

**Evidence policy:** no independent third-party, from-scratch reproduction of the entire first-place training score has been verified in this project. Do not claim that the 10th-place solution is proven reproducible without an independent replication log.

Official references:
- [Kaggle RSNA challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge)
- [Official evaluation rules](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation)
- [First-place write-up](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/writeups/ian-pan-alexandre-cadrin-1st-place-solution-overvi)
- [First-place checkpoint dataset](https://www.kaggle.com/datasets/vaillant/rsna18-pna-checkpoints)
- [10th-place documentation](https://rsna-challenge-2018.readthedocs.io/en/latest/)

## 3. First-place reproduction traps (verified against author README)

- The authors **trained on Stage 1**, not the newly added Stage 2 training examples. Their README instructs downloading challenge data, running `python src/etl/0_Stage1Filter.py`, then `sh prepare_data.sh`.
- Historical environment: Python 2.7, Keras 2.2.0, CUDA 8.0, cuDNN 6.0 and MXNet `mxnet-cu80==1.3.0` for deformable networks. Modern package substitutions are a new experiment, not an exact reproduction.
- `SETTINGS.json` controls paths; grayscale model variants and `.keras/keras.json` can affect behavior.
- The authors provide a ~22 GB package containing **trained and pretrained** weights. Verify that initial weights are actually loaded; existence of a file alone proves nothing.
- For classifiers, the author selects **one checkpoint per fold using highest AUC+F1**, moves and renames it into the expected inference location. RetinaNet also has explicit checkpoint selection; deformable networks use final checkpoints.
- `CUDA_VISIBLE_DEVICES` and per-fold YAML GPU settings can silently differ.
- The original `train_simple.sh` runs one InceptionResNetV2 classifier and five deformable relation networks; the README reports **0.253 on Stage 2 private leaderboard**. This is a lower-complexity target, not a guarantee of the same result.
- Suspected historical script defects or dependency incompatibilities must be verified at a pinned upstream commit before applying fixes. Keep patches separate and recorded.

### Pretrained weights: priority investigation

Distinguish **(a)** NIH15 chest-X-ray-pretrained classifier weights, **(b)** detector backbone initialization such as ResNet-101, and **(c)** final RSNA-trained checkpoints. Check actual filenames, framework load messages, layer match and SHA256 against the exact version used by the chosen script. Do **not** substitute ImageNet weights silently.

Pretrained-weight impact is a **hypothesis**. Compare NIH15 versus ImageNet (or random initialization) only for the **same classifier architecture**, same fold and same training procedure; never compare a classifier AUC directly to detector mAP.

## 4. Metric and dataset integrity

- **Kaggle target metric:** competition-specific average precision averaged across specified IoU thresholds for detection boxes; use the official evaluation description / faithfully ported implementation.
- **Classifier diagnostics:** ROC AUC and F1 (and class balance). These are *not* the Kaggle detection score.
- **Do not equate:** local validation / OOF results, Stage 1 leaderboard and Stage 2 private leaderboard.
- **Freeze dataset lineage:** source archive identifiers, image count, annotation count, Stage 1 filter, DICOM-to-image processing, grayscale/channel order, normalization, resizing, augmentation, patient/ID grouping, and every train/validation/test split.
- Persist a split manifest and hashes. Avoid patient-level leakage; keep validation/test isolated from weight fitting and threshold tuning.
- Log confidence threshold, NMS, IoU thresholds, box format, box resizing/shrinking and ensemble weights. A postprocessing difference may dominate apparent training improvements.

## 5. Staged experiment plan (24-hour full-run constraint)

**Rule:** no new full-day experiment until the zero-training audit and small diagnostic tests pass.

| ID | Type | Change / procedure | Required evidence | Gate |
| --- | --- | --- | --- | --- |
| E0 | No training | Score the existing trained model again with a frozen evaluation script | predictions, exact metric, eval commit, split hash | Score is deterministic for a fixed checkpoint |
| E1 | No training | Run author's **final** checkpoints through the same compatible inference/evaluation path | reference output and differences by image | If reference fails, debug data/inference/metric first |
| E2 | No training | Audit Stage 1 filtering, folds, initial weight provenance, SHA256, environment and upstream scripts | manifest + diff report | No unexplained mismatch |
| E3 | Tiny fit | Overfit a fixed tiny subset (e.g., 16-32 images), no stochastic augmentation | loss, gradients, predictions | Pipeline learns; otherwise fix labels/loss/optimizer |
| E4 | Short fit | Train one model on one fold for a small **fixed step budget** | loss curves, AUC/F1 or AP, GPU/throughput | Stable loss/metrics and checkpoints |
| E5 | 1 full run (~24h) | Reproduce **one frozen baseline**, no changes | run manifest, best checkpoint, validation predictions | Valid and comparable baseline |
| E6 | 1 full run (~24h) | Change **only one** selected hypothesis (e.g., pretrained init), keep E5 fixed otherwise | paired score/curves, exact config diff | Hypothesis supported/refuted |
| E7 | Later full run(s) | Repeat the promising setting with different controlled seeds | score distribution | Quantify run-to-run variation |

**Budget policy:** E0-E2 consume no training budget; E3-E4 use only a small, capped fraction of a full training run, measured on the real GPU. E5-E7 each need explicit justification. An early-loss advantage alone is **not** evidence of superior final mAP.

**Checkpoint-based decision tree:**
1. Author final checkpoints + reference evaluation **fail** -> investigate data version, preprocessing, inference, threshold/NMS, box transforms, and metric.
2. Author checkpoints **match**, own model does not -> investigate init/pretraining, split, actual steps, optimizer/LR, seed, train-time augmentation, failed folds, checkpoint choice.
3. Own validation score matches but private LB does not -> investigate dataset shift, metric equivalence, annotation policy and postprocessing; do not invent a hidden-test ground truth.

## 6. Controlled ablation (after E0-E4)

**H1: Pretraining causes the first-place reproduction gap.**

| Arm | Same model | Initialization | Fixed across arms |
| --- | --- | --- | --- |
| A (canonical) | Chosen first-place classifier | Original NIH15 checkpoint | Split, architecture, image preprocessing, steps, batch size, optimizer, schedule, augmentation, seed, eval |
| B | Same classifier | ImageNet initialization | Exactly as A except initialization |
| C (optional) | Same classifier | Random initialization | Exactly as A except initialization |

First run a short, equal-step feasibility experiment to confirm loading and comparable gradients. Commit to full training only if the audit is complete. Prefer **paired seed and identical split** to isolate initialization; repeat on additional seeds after a credible baseline exists. An arm must not accidentally resume from another arm's checkpoint.

## 7. Minimum run manifest and artifacts

For **every** run, record:
- `run_id`, UTC start/end, owner, goal/hypothesis and expected decision.
- Repository URL, Git commit, dirty diff / local patches, container image digest, Python/framework/CUDA/cuDNN/driver/GPU versions.
- Dataset version + annotation checksum, patient IDs and fold/split manifest checksum.
- Architecture, full initialization path + SHA256, loading logs and missing/unexpected weight keys.
- Seed(s), reproducibility flags, batch size, accumulation, optimizer, LR schedule, total optimizer steps, image size, augmentation and precision.
- Loss curves, validation metrics at **every checkpoint**, checkpoint-selection rule, selected checkpoint hash and inference predictions.
- Inference/evaluation commit, score and NMS/threshold/box settings.
- Time, GPU utilization and any failure/early exit; never infer successful completion from shell return alone.

Recommended *future* artifact layout (not created by this documentation update):

```text
experiments/
  E0-existing-baseline/
    manifest.yaml
    metrics.json
    predictions.csv
    logs/
  E5-canonical/
    manifest.yaml
    metrics.json
    checkpoints/       # large binary files: external storage, not ordinary Git
    logs/
```

Never commit Kaggle DICOM data, large model weights, credentials, or patient-identifiable metadata into this documentation repository. Prefer checksums and storage references.

## 8. Immediate next actions / acceptance checklist

- [ ] Find the user's previous training logs, saved checkpoints, commands and reported score; **do not retrain**.
- [ ] Pin first-place upstream commit and identify the **exact** model and script previously used (full ensemble vs `train_simple.sh`; classifier vs detector).
- [ ] Confirm GPU + driver/runtime; verify original pretrained weights *actually loaded*, with SHA256 and layer-count checks.
- [ ] Produce Stage 1/split/annotation manifest and an evaluation-only smoke test.
- [ ] Execute E0 and, if weights/data available, E1. Record precisely which metric is being compared.
- [ ] Execute E3/E4 only after the no-training checks; prioritize one fold/model.
- [ ] Approve a 24-hour E5 run only with a complete manifest and an explicit expected decision.

## 9. Current evidence status

This README captures the discussion and verified *public* upstream workflow only. The local RSNA repository initially contained only a two-line README; no existing training scripts, datasets, checkpoints, logs, Dockerfiles, or prior evaluation results were present here when the plan was written. **No successful independent training reproduction or verified local result is claimed.**
