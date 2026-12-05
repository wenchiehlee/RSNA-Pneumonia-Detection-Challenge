"""Reproducible RSNA 2018 per-image detection scorer (no model dependencies).

Reference: https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation

Ground-truth boxes: (x, y, width, height) in original-image coordinates.
Predictions: Prediction(confidence, (x, y, width, height)).

Kaggle specifies TP / (TP + FP + FN) at IoU 0.40,...,0.75, averaged
per image and then across images. All predictions must have already passed
the desired confidence threshold, NMS and coordinate rescaling.

For (GT=empty, predictions=empty) the public page is underspecified.
We follow the champion's released evaluator convention: skip that true
negative image (return None). This policy requires independent golden
parity before claiming exact private Kaggle backend equivalence.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Sequence

Box = tuple[float, float, float, float]
DEFAULT_IOU_THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)


@dataclass(frozen=True)
class Prediction:
    confidence: float
    box: Box


@dataclass(frozen=True)
class ImageCase:
    patient_id: str
    truth: tuple[Box, ...]
    predicted: tuple[Prediction, ...]


@dataclass(frozen=True)
class ScoreReport:
    score: float
    unique_images: int
    scored_images: int
    skipped_true_negatives: int
    deduplicated_entries: int


def _check_box(box: Box) -> None:
    if len(box) != 4 or not all(isfinite(v) for v in box):
        raise ValueError(f"Expected finite (x, y, width, height), got {box!r}")
    if box[2] <= 0 or box[3] <= 0:
        raise ValueError(f"Box width and height must be positive: {box!r}")


def _iou(a: Box, b: Box) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    return intersection / (a[2] * a[3] + b[2] * b[3] - intersection)


def score_image(
    truth: Sequence[Box],
    predicted: Sequence[Prediction],
    thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
) -> float | None:
    """Score one image using confidence-ordered, one-to-one IoU matching.

    True negatives with no predicted or ground-truth boxes return None,
    matching the champion's published local scorer convention.
    """
    if not thresholds or any(not isfinite(t) or t < 0 or t > 1 for t in thresholds):
        raise ValueError("IoU thresholds must be nonempty and within [0, 1]")
    for box in truth:
        _check_box(box)
    for pred in predicted:
        _check_box(pred.box)
        if not isfinite(pred.confidence):
            raise ValueError("Prediction confidence must be finite")

    if not truth and not predicted:
        return None
    if not truth or not predicted:
        return 0.0

    # Python's stable sort preserves input order for equal confidences.
    ordered = sorted(predicted, key=lambda p: p.confidence, reverse=True)
    overlaps = [[_iou(pred.box, gt) for gt in truth] for pred in ordered]
    threshold_scores = []
    for threshold in thresholds:
        matched_truth: set[int] = set()
        tp = 0
        for candidate_ious in overlaps:
            choices = (
                (value, gt_index)
                for gt_index, value in enumerate(candidate_ious)
                if gt_index not in matched_truth and value >= threshold
            )
            best = max(choices, default=None)
            if best is not None:
                matched_truth.add(best[1])
                tp += 1
        fp = len(ordered) - tp
        fn = len(truth) - tp
        threshold_scores.append(tp / (tp + fp + fn))
    return sum(threshold_scores) / len(threshold_scores)


def score_records(
    records: Iterable[ImageCase],
    *,
    expected_ids: Sequence[str] | None = None,
) -> ScoreReport:
    """Deduplicate exact DDP padding repeats, reject conflicting repeats.

    expected_ids checks evaluation coverage on a pre-agreed holdout.
    Do not substitute a training or checkpoint-selection validation fold
    for an unseen benchmark when comparing models.
    """
    unique: dict[str, ImageCase] = {}
    duplicates = 0
    for record in records:
        if not record.patient_id:
            raise ValueError("Empty patient ID")
        if record.patient_id in unique:
            if unique[record.patient_id] != record:
                raise ValueError(f"Conflicting repeated patient ID: {record.patient_id}")
            duplicates += 1
        else:
            unique[record.patient_id] = record
    if expected_ids is not None:
        expected = list(expected_ids)
        if len(expected) != len(set(expected)):
            raise ValueError("Duplicate IDs in expected holdout manifest")
        missing = set(expected) - set(unique)
        unexpected = set(unique) - set(expected)
        if missing or unexpected:
            raise ValueError(
                f"Holdout coverage mismatch: {len(missing)} missing, "
                f"{len(unexpected)} unexpected"
            )
    values = [score_image(case.truth, case.predicted) for case in unique.values()]
    scored = [score for score in values if score is not None]
    if not scored:
        raise ValueError("No scoreable images: all cases are empty true negatives")
    return ScoreReport(
        score=sum(scored) / len(scored),
        unique_images=len(unique),
        scored_images=len(scored),
        skipped_true_negatives=len(values) - len(scored),
        deduplicated_entries=duplicates,
    )
