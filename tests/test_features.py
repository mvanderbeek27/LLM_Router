import unittest

import support

support.require("numpy", "scipy", "sklearn", "joblib", "pandas")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import router_cli

PROBES = [p["p"] for p in support.read_web("parity-fixtures.json")]


class FeatureCopies(unittest.TestCase):
    def test_every_script_computes_the_same_features(self):
        modules = [support.load("routing_experiment"), support.load("improved_train"),
                   support.load("error_analysis"),
                   support.load("energy_benchmark", ["psutil", "pynvml"])]
        for p in PROBES:
            expected = router_cli.feats(p)
            for m in modules:
                self.assertEqual(m.feats(p), expected, (m.__name__, p[:60]))


class CommittedModel(unittest.TestCase):
    def test_python_features_reproduce_the_fixtures(self):
        model = support.read_web("router-model.json")
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode",
                              vocabulary=model["vocab"])
        vec.idf_ = np.array(model["idf"])
        fixtures = support.read_web("parity-fixtures.json")
        prompts = [f["p"] for f in fixtures]
        feats = np.array([router_cli.feats(p) for p in prompts], float)
        scores = (vec.transform(prompts) @ np.array(model["coef"]) + model["b"]
                  + ((feats - model["fmean"]) / model["fscale"]) @ np.array(model["fcoef"]))
        for f, d in zip(fixtures, scores):
            self.assertAlmostEqual(d, f["d"], delta=1e-5, msg=f["p"][:60])

    def test_tiers_match_the_experiment_energies(self):
        experiment = support.load("routing_experiment")
        for name in ("router-model.json", "router-model-5000.json", "router-model-8000.json"):
            tiers = support.read_web(name)["tiers"]
            self.assertEqual([(t["m"], t["j"]) for t in tiers], experiment.TIERS)


class Frontier(unittest.TestCase):
    def test_energy_includes_router_cost_once_per_prompt(self):
        experiment = support.load("routing_experiment")
        required = np.array([0, 1, 2, 3])
        caps = np.array([-0.5, 0.0, 0.5])
        pts = experiment.frontier(np.array([-1.0, -0.25, 0.25, 1.0]), required, caps, 2.0, 4,
                                  spread=0.0, n_pts=1)
        self.assertEqual(pts[0][0], 1.0)
        self.assertAlmostEqual(pts[0][1], sum(e for _, e in experiment.TIERS) + 8.0)
        self.assertIsNone(experiment.energy_at(pts, 1.1))


if __name__ == "__main__":
    unittest.main()
