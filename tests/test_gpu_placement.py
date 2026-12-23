import unittest
from unittest import mock

import support


class GpuPlacement(unittest.TestCase):
    def test_reads_the_requested_model_not_a_sibling_tag(self):
        bench = support.load("run_energy_benchmark_nvidia", ["requests", "codecarbon"])
        bench.requests.get.return_value.json.return_value = {"models": [
            {"name": "llama3.2:1b", "size": 100, "size_vram": 100},
            {"name": "llama3.2:3b", "size": 100, "size_vram": 40},
        ]}
        self.assertEqual(bench.gpu_placement("llama3.2:3b"), 40.0)


if __name__ == "__main__":
    unittest.main()
