import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import support

support.require("numpy", "scipy", "sklearn", "joblib", "pandas")

import pandas as pd

import export_router


class Scored(Exception):
    pass


def split(sample=None):
    n = sample or 50
    df = pd.DataFrame({"prompt": ["p"] * n, "difficulty": [0.0] * n})
    return df, df


class ExportCache(unittest.TestCase):
    def bundle_used(self, *args):
        with mock.patch("sys.argv", ["export_router.py", *args]), \
                mock.patch.object(export_router, "predict", side_effect=Scored) as predict, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(Scored):
                export_router.main()
        return predict.call_args.args[0]

    def test_a_sampled_run_does_not_become_the_full_model(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(export_router, "CACHE", str(Path(tmp) / "router_model.joblib")), \
                mock.patch.object(export_router, "split_heldout", split), \
                mock.patch.object(export_router.router_cli, "build_bundle",
                                  lambda prompts, targets: {"trained_on": len(prompts)}):
            self.assertEqual(self.bundle_used("--sample", "10"), {"trained_on": 10})
            self.assertEqual(self.bundle_used(), {"trained_on": 50})
            self.assertEqual(self.bundle_used("--sample", "20"), {"trained_on": 20})


if __name__ == "__main__":
    unittest.main()
