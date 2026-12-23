import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import support

support.require("pandas")

import pandas as pd


class PrepPrompts(unittest.TestCase):
    def test_writes_a_stratified_sample(self):
        prep = support.load("prep_prompts", ["datasets"])
        df = pd.DataFrame({"prompt": [f"please explain topic number {i} today" for i in range(500)],
                           "difficulty": [i / 100 for i in range(500)]})
        prep.load_dataset = mock.Mock(return_value=mock.Mock(to_pandas=lambda: df))
        with tempfile.TemporaryDirectory() as tmp:
            prep.OUT = str(Path(tmp) / "prompts.jsonl")
            with contextlib.redirect_stdout(io.StringIO()):
                prep.main()
            rows = [json.loads(line) for line in Path(prep.OUT).read_text().splitlines()]
        self.assertEqual([r["bin"] for r in rows], [b for b in range(5) for _ in range(20)])


if __name__ == "__main__":
    unittest.main()
