import argparse
import gzip
import json
import os
import sys
import unicodedata

import joblib
import numpy as np
from scipy import sparse, stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import router_cli
import routing_experiment

CACHE = os.path.expanduser("~/.cache/llm-router-web/router_model.joblib")
FIXTURE_COUNT = 500
COEF_DECIMALS = 8
IDF_DECIMALS = 6

EDGE_CASES = [
    "",
    "   ",
    "Hi",
    "What is the capital of France?",
    "Café déjà vu naïve façade résumé",
    "ÇA VA? OUI! Ünïcödé ÀÉÎÕÜ",
    "日本語のテキストです。これはテストです。",
    "Привет, как дела? Это тест.",
    "emoji 😀 test 🚀 done",
    "snake_case and __dunder__ names with x_1 y_2",
    "Calculate 3+4*5-6/2^3 % 7 = ?",
    "Write a Python function that sorts a list; it must be exactly 10 lines, without recursion.",
    "Prove that sqrt(2) is irrational, step-by-step, and justify each claim.",
    "NASA and the FBI met in Paris on 12 May 2020. Then IBM joined.",
    "Arabic digits ٣٤٥ and fullwidth １２３ mixed with 456",
    "a b c d e f g h",
    "ﬁne ﬂow ① ² ½ Ⅷ",
    "Line one.\nLine two!\n\nLine three?? Line four...",
    "Dotted Iİstanbul and final sigma ΟΔΥΣΣΕΥΣ",
    "tab\tseparated nbsp emspace words　ideographic",
    "ÀB́C combining marks: é ö ñ",
    "Who, what, when, where, why, how, whom, whose, which?",
]


def split_heldout(sample=None):
    from datasets import load_dataset
    df = load_dataset(router_cli.DATASET, split="train").to_pandas()
    if sample:
        df = df.sample(n=min(sample, len(df)), random_state=42).reset_index(drop=True)
    df = df[df["prompt"].astype(str).str.strip().astype(bool)].reset_index(drop=True)
    return train_test_split(df, test_size=0.2, random_state=42)


def cache_path(sample):
    if not sample:
        return CACHE
    stem, ext = os.path.splitext(CACHE)
    return f"{stem}_sample{sample}{ext}"


def load_or_train(train, retrain, sample=None):
    path = cache_path(sample)
    if os.path.exists(path) and not retrain:
        return joblib.load(path)
    bundle = router_cli.build_bundle(train["prompt"].tolist(),
                                     train["difficulty"].to_numpy(float))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def predict(bundle, prompts):
    T = bundle["vec"].transform(prompts)
    E = bundle["sc"].transform(np.asarray([router_cli.feats(p) for p in prompts]))
    return bundle["ridge"].predict(sparse.hstack([T, E]).tocsr())


def tier_cuts(preds, labels):
    mean, std = preds.mean(), preds.std()
    truth_z = routing_experiment.zscore(labels)
    n = len(routing_experiment.TIERS)
    caps_z = np.quantile(truth_z, [k / n for k in range(1, n)])
    return (caps_z * (std + 1e-9) + mean).tolist()


def tier_of(d, cuts):
    return int(np.digitize(d, cuts))


def combining_ranges():
    out = []
    start = prev = None
    for cp in range(0x110000):
        if unicodedata.combining(chr(cp)):
            if start is None:
                start = cp
            elif cp != prev + 1:
                out.extend([start, prev - start + 1])
                start = cp
            prev = cp
    if start is not None:
        out.extend([start, prev - start + 1])
    return out


def r(values, nd):
    return [round(float(v), nd) for v in values]


def build_payload(vec, scaler, ridge, cuts):
    inv = sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])
    assert [i for _, i in inv] == list(range(len(inv)))
    v = len(inv)
    coef = ridge.coef_
    assert len(coef) == v + 10
    assert vec.get_params()["stop_words"] is None
    assert vec.get_params()["token_pattern"] == r"(?u)\b\w\w+\b"
    assert vec.get_params()["use_idf"] and vec.get_params()["smooth_idf"]
    return {
        "v": 1,
        "tf": {
            "lower": bool(vec.lowercase),
            "ngram": list(vec.ngram_range),
            "sublinear": bool(vec.sublinear_tf),
            "norm": vec.norm,
            "accents": vec.strip_accents,
            "combining": combining_ranges(),
        },
        "vocab": [t for t, _ in inv],
        "idf": r(vec.idf_, IDF_DECIMALS),
        "coef": r(coef[:v], COEF_DECIMALS),
        "fcoef": r(coef[v:], COEF_DECIMALS),
        "b": round(float(ridge.intercept_), COEF_DECIMALS),
        "fmean": r(scaler.mean_, 8),
        "fscale": r(scaler.scale_, 8),
        "fnames": router_cli.FEATURE_NAMES,
        "bloom": {str(k): sorted(w) for k, w in router_cli.BLOOM.items()},
        "constraint": sorted(router_cli.CONSTRAINT),
        "wh": sorted(router_cli.WH),
        "cuts": r(cuts, 6),
        "tiers": [{"m": name, "j": joules} for name, joules in routing_experiment.TIERS],
    }


def write_json(payload, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    raw = os.path.getsize(path)
    gz = len(gzip.compress(open(path, "rb").read(), 9))
    return raw, gz


def prune(bundle, train, keep):
    vec, ridge = bundle["vec"], bundle["ridge"]
    v = len(vec.vocabulary_)
    order = np.argsort(-np.abs(ridge.coef_[:v]))[:keep]
    kept_terms = sorted((t for t, i in vec.vocabulary_.items() if i in set(order.tolist())))
    new_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode",
                              vocabulary=kept_terms)
    prompts = train["prompt"].tolist()
    T = new_vec.fit_transform(prompts)
    E = bundle["sc"].transform(np.asarray([router_cli.feats(p) for p in prompts]))
    new_ridge = Ridge(alpha=1.0).fit(sparse.hstack([T, E]).tocsr(),
                                     train["difficulty"].to_numpy(float))
    return {"vec": new_vec, "sc": bundle["sc"], "ridge": new_ridge}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--prune-to", type=int, nargs="*", default=[5000])
    args = ap.parse_args()

    train, test = split_heldout(args.sample)
    bundle = load_or_train(train, args.retrain, args.sample)
    prompts = test["prompt"].tolist()
    labels = test["difficulty"].to_numpy(float)
    preds = predict(bundle, prompts)
    cuts = tier_cuts(preds, labels)
    print(f"held-out prompts: {len(prompts)}  Spearman vs label: {stats.spearmanr(preds, labels)[0]:.4f}")
    print("tier cuts:", [round(c, 4) for c in cuts])
    tiers = np.digitize(preds, cuts)
    print("tier shares:", np.bincount(tiers, minlength=4) / len(tiers))

    payload = build_payload(bundle["vec"], bundle["sc"], bundle["ridge"], cuts)
    raw, gz = write_json(payload, os.path.join(HERE, "router-model.json"))
    print(f"router-model.json  raw {raw/1024:.1f} KB  gzip {gz/1024:.1f} KB  vocab {len(payload['vocab'])}")

    for keep in args.prune_to:
        pb = prune(bundle, train, keep)
        pp = predict(pb, prompts)
        pcuts = tier_cuts(pp, labels)
        pay = build_payload(pb["vec"], pb["sc"], pb["ridge"], pcuts)
        name = f"router-model-{keep}.json"
        raw, gz = write_json(pay, os.path.join(HERE, name))
        agree = np.mean(np.digitize(pp, pcuts) == tiers)
        print(f"{name}  raw {raw/1024:.1f} KB  gzip {gz/1024:.1f} KB  "
              f"Spearman vs label {stats.spearmanr(pp, labels)[0]:.4f}  "
              f"Spearman vs full {stats.spearmanr(pp, preds)[0]:.4f}  tier agreement vs full {agree:.4f}")

    rng = np.random.default_rng(7)
    idx = rng.choice(len(prompts), FIXTURE_COUNT - len(EDGE_CASES), replace=False)
    chosen = [prompts[i] for i in idx] + EDGE_CASES
    d = predict(bundle, chosen)
    fixtures = [{"p": p, "d": float(x), "t": tier_of(x, cuts)} for p, x in zip(chosen, d)]
    with open(os.path.join(HERE, "parity-fixtures.json"), "w", encoding="utf-8") as f:
        json.dump(fixtures, f, ensure_ascii=False, separators=(",", ":"))
    print("parity-fixtures.json", os.path.getsize(os.path.join(HERE, "parity-fixtures.json")) // 1024, "KB")


if __name__ == "__main__":
    main()
