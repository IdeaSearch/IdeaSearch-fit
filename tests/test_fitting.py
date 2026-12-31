import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from IdeaSearch_fit import IdeaSearchFitter


class FitTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        x = np.arange(1., 11.)
        self.options = dict(result_path=tmp.name, data={"x": x[:, None], "y": x*x},
                            auto_polish=False, generate_fuzzy=False,
                            baseline_metric_value=1., good_metric_value=.01)
        mock = patch("IdeaSearch_fit.fitter.get_available_models", return_value=[])
        self.models = mock.start()
        self.addCleanup(mock.stop)

    def test_offline(self):
        fitter = IdeaSearchFitter(**self.options)
        score, info = fitter.evaluate_func("x1*x1")
        self.models.assert_not_called()
        self.assertGreater(score, 80)
        self.assertEqual(json.loads(info)["mean square error"], 0)
        self.assertIn("x1", fitter.get_best_fit())

    def test_model_only_required_when_used(self):
        self.options.update(output_name="y", auto_polish=False, generate_fuzzy=True)
        fitter = IdeaSearchFitter(**self.options)
        self.models.assert_not_called()
        with self.assertRaisesRegex(ValueError, "generate_fuzzy"):
            fitter.postprocess_func("example")
        self.options["auto_polish"] = True
        with self.assertRaisesRegex(ValueError, "auto_polish"):
            IdeaSearchFitter(**self.options)

    def test_perfect_log_fit(self):
        fitter = IdeaSearchFitter(**self.options, metric_mapping="logarithm")
        with patch.object(fitter, "_get_idea_optimal_result", return_value=([1.], 0.)):
            score, info = fitter.evaluate_func("param1*x1*x1")
        self.assertEqual(score, 100)
        self.assertEqual(json.loads(info)["best_numeric_ansatz"], fitter.get_best_fit())
        record, = fitter.get_pareto_frontier().values()
        self.assertEqual(record["score"], 100)
        path = Path(self.options["result_path"]) / "pareto_data.json"
        self.assertEqual(list(json.loads(path.read_text()).values()), [record])

    def test_nonfinite_formula_does_not_replace_valid_fit(self):
        fitter = IdeaSearchFitter(**self.options)
        fitter.evaluate_func("x1")
        best = fitter.get_best_fit()
        self.assertEqual(fitter.evaluate_func("log(-x1)")[0], -1)
        self.assertEqual(best, fitter.get_best_fit())

    def test_mapping(self):
        for mode in ("linear", "logarithm"):
            fitter = IdeaSearchFitter(**self.options, metric_mapping=mode)
            self.assertAlmostEqual(fitter._metric_mapper(1), 20)
            self.assertAlmostEqual(fitter._metric_mapper(.01), 80)
        self.options["good_metric_value"] = 0
        with self.assertRaises(ValueError):
            IdeaSearchFitter(**self.options, metric_mapping="logarithm")
        self.options.update(baseline_metric_value=None, good_metric_value=None)
        with patch.object(IdeaSearchFitter, "_get_idea_optimal_result", return_value=([1., 0.], 0.)):
            fitter = IdeaSearchFitter(**self.options)
        self.assertEqual(fitter._metric_mapper(0), 100)
        self.assertEqual(fitter._metric_mapper(1), 0)

    def test_explicit_and_default_translators(self):
        self.options.update(output_name="y", generate_fuzzy=True)
        for configured in ("chosen", None):
            self.models.return_value = ["default"]
            fitter = IdeaSearchFitter(**self.options, fuzzy_translator=configured)
            with patch("IdeaSearch_fit.fitter.get_answer", return_value="x1*x1") as ask:
                self.assertEqual(fitter.postprocess_func("example"), "x1*x1")
            self.assertEqual(ask.call_args.kwargs["model"], configured or "default")
