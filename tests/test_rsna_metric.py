"""CPU-only regression tests for the RSNA local metric implementation."""
import unittest

from src.rsna_metric import ImageCase, Prediction, score_image, score_records


B = (10.0, 10.0, 20.0, 20.0)
OTHER = (100.0, 100.0, 20.0, 20.0)


def pred(box=B, confidence=0.9):
    return Prediction(confidence, box)


def case(name, truth=(B,), predicted=(pred(),)):
    return ImageCase(name, truth, predicted)


class RSNAMetricTests(unittest.TestCase):
    def test_perfect_detection(self):
        self.assertEqual(score_image((B,), (pred(),)), 1.0)

    def test_missed_detection(self):
        self.assertEqual(score_image((B,), ()), 0.0)

    def test_negative_false_positive_is_zero(self):
        self.assertEqual(score_image((), (pred(),)), 0.0)

    def test_true_negative_skipped_by_champion_convention(self):
        self.assertIsNone(score_image((), ()))

    def test_duplicate_box_counts_as_false_positive(self):
        self.assertEqual(score_image((B,), (pred(B, 0.9), pred(B, 0.5))), 0.5)

    def test_one_to_one_matching_with_multiple_truths(self):
        self.assertEqual(
            score_image((B, OTHER), (pred(B, 0.9), pred(OTHER, 0.8))), 1.0
        )
        self.assertEqual(
            score_image((B, OTHER), (pred(B, 0.9),)), 0.5
        )

    def test_iou_boundary_inclusive(self):
        # 20x20 GT; 20x20 predicted shifted by 5px horizontally:
        # IoU = 300 / 500 = 0.6; passes 0.6 but fails 0.65.
        moved = (15.0, 10.0, 20.0, 20.0)
        self.assertEqual(score_image((B,), (pred(moved),), (0.6,)), 1.0)
        self.assertEqual(score_image((B,), (pred(moved),), (0.65,)), 0.0)

    def test_mean_is_per_image_not_pooled(self):
        result = score_records([
            case("one"),
            case("two", truth=(B,), predicted=()),
            case("three", truth=(), predicted=(pred(),)),
            case("four", truth=(), predicted=()),
        ], expected_ids=("one", "two", "three", "four"))
        self.assertAlmostEqual(result.score, 1.0 / 3.0)
        self.assertEqual(result.unique_images, 4)
        self.assertEqual(result.scored_images, 3)
        self.assertEqual(result.skipped_true_negatives, 1)

    def test_identical_ddp_padding_is_deduplicated(self):
        rows = [case("a"), case("b", predicted=()), case("a")]
        result = score_records(rows, expected_ids=("a", "b"))
        self.assertEqual(result.deduplicated_entries, 1)
        self.assertEqual(result.unique_images, 2)
        self.assertEqual(result.score, 0.5)

    def test_ddp_conflict_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            score_records([case("a"), case("a", predicted=())])

    def test_rank_zero_only_missing_ids_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            score_records([case("a")], expected_ids=("a", "b"))

    def test_unexpected_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            score_records([case("a"), case("b")], expected_ids=("a",))

    def test_ambiguous_or_invalid_boxes_rejected(self):
        with self.assertRaises(ValueError):
            score_image((B,), (pred((0.0, 0.0, 0.0, 1.0)),))
        with self.assertRaises(ValueError):
            score_image((B,), (pred(B, float("nan")),))

    def test_empty_population_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "No scoreable"):
            score_records([case("true-negative", truth=(), predicted=())])


if __name__ == "__main__":
    unittest.main()
