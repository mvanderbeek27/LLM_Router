# Browser router

Runs the deployed difficulty router (TF-IDF + 10 handcrafted features + Ridge) in the browser with no dependencies.

## Files

| File | What it is |
|---|---|
| `export_router.py` | Trains (or loads the cached) router, writes the model JSON, pruned variants and parity fixtures |
| `router.js` | ES module: `loadRouter(json)` returns `{ score(prompt) }` |
| `router-model.json` | Full model (20,000 TF-IDF terms) |
| `router-model-5000.json`, `router-model-8000.json` | Pruned variants (highest absolute Ridge coefficient, Ridge refit on the kept terms) |
| `parity-fixtures.json` | 500 held-out prompts plus edge cases with Python's difficulty and tier |
| `parity.test.mjs` | Asserts JS matches Python within 1e-6 and the tier matches on every fixture |
| `examples.json` | Six hand-picked held-out prompts for tap-to-try |

## Regenerate

```
python -m venv ~/.cache/llm-router-venv
~/.cache/llm-router-venv/bin/pip install numpy scipy pandas scikit-learn joblib datasets
~/.cache/llm-router-venv/bin/python web/export_router.py --prune-to 5000 8000
node --test web/
```

The trained bundle is cached at `~/.cache/llm-router-web/router_model.joblib`; pass `--retrain` to rebuild it.
The exporter reuses `src/router_cli.py` (features, training) and `src/routing_experiment.py` (tier energies).

## Tier thresholds

`routing_experiment.py` routes by z-scored rank into four quantile bands. The exporter reproduces that at zero offset:
the router's held-out predictions are z-scored, the cut points are the quartiles of the z-scored held-out labels, and
the three cuts are stored in raw difficulty units (`cuts` in the JSON). A prompt goes to tier `k` where `k` is the number of cuts at or below its difficulty.
The experiment itself uses the fine-tuned model's scores as the truth; the exporter uses the dataset labels, since they need no torch.

## Usage

```js
import { loadRouter } from "./router.js";
const router = loadRouter(await (await fetch("router-model.json")).json());
router.score("Write a sonnet about time travel.");
```
