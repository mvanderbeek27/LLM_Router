import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { loadRouter } from "./router.js";

const read = (name) => JSON.parse(readFileSync(new URL(name, import.meta.url), "utf8"));
const present = existsSync(new URL("./parity-fixtures.json", import.meta.url));

test("JS scorer matches Python difficulty and tier on every fixture", { skip: !present && "run export_router.py first" }, () => {
  const router = loadRouter(read("./router-model.json"));
  const fixtures = read("./parity-fixtures.json");
  let maxErr = 0;
  let tierMatches = 0;
  const bad = [];
  for (const { p, d, t } of fixtures) {
    const out = router.score(p);
    const err = Math.abs(out.difficulty - d);
    maxErr = Math.max(maxErr, err);
    if (out.tier === t) tierMatches++;
    if (err > 1e-6 || out.tier !== t) bad.push({ p: p.slice(0, 60), py: d, js: out.difficulty });
  }
  console.log(`fixtures ${fixtures.length}  max abs error ${maxErr.toExponential(3)}  tier agreement ${tierMatches}/${fixtures.length}`);
  assert.deepEqual(bad, []);
});

test("score result shape and energy arithmetic", () => {
  const router = loadRouter(read("./router-model.json"));
  const r = router.score("Explain the proof of the central limit theorem.");
  assert.equal(r.savedJ, r.largestEnergyJ - r.energyJ);
  assert.ok(Math.abs(r.savedPct - (r.savedJ / r.largestEnergyJ) * 100) < 1e-12);
  assert.equal(router.score("").tier >= 0, true);
});

test("pruned variants are internally consistent and score", () => {
  for (const size of [5000, 8000]) {
    const model = read(`./router-model-${size}.json`);
    assert.equal(model.vocab.length, size);
    assert.equal(model.idf.length, size);
    assert.equal(model.coef.length, size);
    assert.ok(Number.isFinite(loadRouter(model).score("Prove that sqrt(2) is irrational.").difficulty));
  }
});

test("shipped examples match the router", () => {
  const router = loadRouter(read("./router-model.json"));
  for (const e of read("./examples.json")) {
    const out = router.score(e.prompt);
    assert.ok(Math.abs(out.difficulty - e.difficulty) < 1e-3, e.prompt);
    assert.equal(out.tier, e.tier);
    assert.equal(out.model, e.model);
  }
});

test("a missing prompt scores like an empty one", () => {
  const router = loadRouter(read("./router-model.json"));
  const empty = router.score("").difficulty;
  assert.equal(router.score(null).difficulty, empty);
  assert.equal(router.score(undefined).difficulty, empty);
});
