import unittest

import numpy as np

from pureml.evaluation import confusion_matrix, f1, precision
from pureml.machinery import Tensor, is_grad_enabled
from pureml.training_utils import TensorDataset

from unittest.mock import Mock

class LookupModel:
    def __init__(self, predictions, training=True):
        self.predictions = np.asarray(predictions)
        self.training = training

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def __call__(self, inputs):
        assert not self.training
        assert not is_grad_enabled()
        return Tensor(self.predictions[inputs.data.astype(int)], requires_grad=False)


class TestConfusionMatrix(unittest.TestCase):
    def test_counts_follow_explicit_class_order_across_batches(self):
        model = LookupModel([2, 1, 2, 0, 0])
        data = TensorDataset(np.arange(5), np.array([2, 0, 2, 1, 0]))
        result = confusion_matrix(model, data, classes=[2, 0, 1, 3], batch_size=2)
        np.testing.assert_array_equal(result, [
            [2, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0],
        ])
        self.assertEqual(result.dtype, np.dtype(np.int64))
        self.assertTrue(model.training)

    def test_scores_and_one_hot_targets(self):
        model = LookupModel([[0.1, 0.9], [0.7, 0.3], [0.2, 0.8]], training=False)
        data = TensorDataset(np.arange(3), np.eye(2)[[0, 0, 1]])
        np.testing.assert_array_equal(confusion_matrix(model, data, [1, 0]), [[1, 0], [1, 1]])
        self.assertFalse(model.training)

    def test_non_contiguous_class_indices(self):
        model = LookupModel([10, -2, 10])
        data = TensorDataset(np.arange(3), np.array([-2, -2, 10]))
        np.testing.assert_array_equal(confusion_matrix(model, data, [-2, 10]), [[1, 1], [0, 1]])

    def test_empty_dataset_returns_zero_counts(self):
        model = LookupModel([])
        data = TensorDataset(np.array([], dtype=int), np.array([], dtype=int))
        np.testing.assert_array_equal(confusion_matrix(model, data, [2, 0]), np.zeros((2, 2)))
        self.assertTrue(model.training)

    def test_invalid_classes(self):
        data = TensorDataset(np.arange(1), np.array([0]))
        for classes in ([], [0, 0], [0, 1.5]):
            with self.subTest(classes=classes), self.assertRaises(ValueError):
                confusion_matrix(LookupModel([0]), data, classes)

    def test_unknown_labels_restore_training_mode(self):
        for predictions, targets in (([2], [0]), ([0], [2])):
            for training in (True, False):
                with self.subTest(predictions=predictions, targets=targets, training=training):
                    model = LookupModel(predictions, training=training)
                    data = TensorDataset(np.arange(1), np.array(targets))
                    with self.assertRaisesRegex(ValueError, 'classes'):
                        confusion_matrix(model, data, [0, 1])
                    self.assertEqual(model.training, training)

    def test_prediction_failure_restores_training_mode(self):
        class FailingModel(LookupModel):
            def __call__(self, inputs):
                raise RuntimeError('synthetic prediction failure')

        model = FailingModel([])
        data = TensorDataset(np.arange(1), np.array([0]))
        with self.assertRaisesRegex(RuntimeError, 'synthetic'):
            confusion_matrix(model, data, [0])
        self.assertTrue(model.training)

    def test_prediction_and_target_lengths_must_match(self):
        class ShortModel(LookupModel):
            def __call__(self, inputs):
                return Tensor(np.array([0]), requires_grad=False)

        model = ShortModel([])
        data = TensorDataset(np.arange(2), np.array([0, 1]))
        with self.assertRaisesRegex(ValueError, 'shape'):
            confusion_matrix(model, data, [0, 1])
        self.assertTrue(model.training)


class TestPrecision(unittest.TestCase):
    def test_per_class(self):
        model = LookupModel([0, 1, 1, 1, 2, 0])
        data = TensorDataset(np.arange(6), np.array([0, 0, 1, 1, 2, 2]))

        result = precision(model, data, classes=[0, 1, 2], average=None)
        np.testing.assert_allclose(result, [0.5, 2/3, 1.0])

    def test_averaging_modes(self):
        model = LookupModel([0, 1, 1, 1, 2, 0])
        data = TensorDataset(np.arange(6), np.array([0, 0, 1, 1, 2, 2]))

        res_macro = precision(model, data, classes=[0, 1, 2], average="macro")
        self.assertAlmostEqual(res_macro, 13/18)

        res_micro = precision(model, data, classes=[0, 1, 2], average="micro")
        self.assertAlmostEqual(res_micro, 2/3)

        res_weighted = precision(model, data, classes=[0, 1, 2], average="weighted")
        self.assertAlmostEqual(res_weighted, 13/18)

    def test_zero_division(self):
        model = LookupModel([0, 0, 0])
        data = TensorDataset(np.arange(3), np.array([1, 1, 1]))

        res_0 = precision(model, data, classes=[0, 1], average=None, zero_division=0.0)
        np.testing.assert_allclose(res_0, [0.0, 0.0])

        res_1 = precision(model, data, classes=[0, 1], average=None, zero_division=1.0)
        np.testing.assert_allclose(res_1, [0.0, 1.0])

        with self.assertWarns(RuntimeWarning):
            res_warn = precision(model, data, classes=[0, 1], average=None, zero_division="warn")
            np.testing.assert_allclose(res_warn, [0.0, 0.0])

    def test_invalid_parameters(self):
        model = Mock()
        data = Mock()

        with self.assertRaisesRegex(
            ValueError,
            "average must be None, 'micro', 'macro', or 'weighted'",
        ):
            precision(model, data, classes=[0], average="invalid")
        model.assert_not_called()

        with self.assertRaises(ValueError):
            precision(model, data, classes=[0], zero_division="invalid")
        model.assert_not_called()

    def test_weighted_differs_from_macro(self):
        model = LookupModel([0, 0, 0, 0, 1, 0, 1, 2, 2])
        data = TensorDataset(np.arange(9), np.array([0, 0, 0, 0, 0, 1, 1, 2, 2]))

        macro = precision(model, data, classes=[0, 1, 2], average="macro")
        weighted = precision(model, data, classes=[0, 1, 2], average="weighted")

        self.assertAlmostEqual(macro, 23 / 30)
        self.assertAlmostEqual(weighted, 7 / 9)
        self.assertNotAlmostEqual(macro, weighted)


class TestF1(unittest.TestCase):
    def test_class_order_across_batches(self):
        model = LookupModel([10, -2, 10, 10, 10])
        data = TensorDataset(np.arange(5), np.array([10, -2, -2, -2, 10]))
        scores = f1(model, data, classes=[-2, 10], batch_size=2)
        np.testing.assert_allclose(scores, [1/2, 2/3])
        self.assertTrue(model.training)

    def test_averages_with_unequal_support(self):
        # True counts [3, 2, 1], predicted counts [2, 3, 1], correct [2, 1, 0].
        model = LookupModel([0, 0, 1, 1, 2, 1])
        data = TensorDataset(np.arange(6), np.array([0, 0, 0, 1, 1, 2]))
        for average, expected in (("micro", 1/2), ("macro", 2/5), ("weighted", 8/15)):
            with self.subTest(average=average):
                result = f1(model, data, [0, 1, 2], average=average)
                self.assertAlmostEqual(result, expected)

    def test_only_classes_missing_from_both_sides_use_fallback(self):
        model = LookupModel([0, 0])
        data = TensorDataset(np.arange(2), np.array([1, 1]))
        classes = [0, 1, 2]
        np.testing.assert_array_equal(f1(model, data, classes, zero_division=1), [0, 0, 1])
        with self.assertWarns(RuntimeWarning):
            scores = f1(model, data, classes, zero_division="warn")
        np.testing.assert_array_equal(scores, [0, 0, 0])

    def test_scores_and_one_hot_targets_with_absent_class(self):
        model = LookupModel([[0.2, 0.7, 0.1], [0.8, 0.1, 0.1]], training=False)
        data = TensorDataset(np.arange(2), np.eye(3)[[1, 0]])
        classes = [2, 0, 1]
        np.testing.assert_array_equal(f1(model, data, classes), [0, 1, 1])
        self.assertAlmostEqual(f1(model, data, classes, average="macro"), 2/3)
        self.assertEqual(f1(model, data, classes, average="weighted"), 1.0)
        self.assertEqual(f1(model, data, classes, average="micro"), 1.0)
        self.assertFalse(model.training)

    def test_empty_dataset(self):
        model = LookupModel([])
        data = TensorDataset(np.arange(0), np.arange(0))
        np.testing.assert_array_equal(f1(model, data, [0, 1]), [0, 0])
        for average in ("micro", "macro", "weighted"):
            with self.subTest(average=average):
                self.assertEqual(f1(model, data, [0, 1], zero_division=1, average=average), 1.0)
                with self.assertWarns(RuntimeWarning):
                    value = f1(model, data, [0, 1], zero_division="warn", average=average)
                self.assertEqual(value, 0.0)

    def test_invalid_options_before_inference(self):
        model = Mock()
        for option in ("average", "zero_division"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, option):
                f1(model, Mock(), [0], **{option: "invalid"})
        model.assert_not_called()
