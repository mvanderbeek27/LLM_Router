const MAX_PROMPT_CHARS = 100000;
const WORD = "[\\p{L}\\p{N}_]";
const TOKEN_RE = new RegExp(`${WORD}{2,}`, "gu");
const WORDS_RE = new RegExp(`${WORD}+`, "gu");
const VOWELS_RE = /[aeiouy]+/g;
const SENTENCE_SPLIT_RE = /[.!?]+/;
const NON_SPACE_RE = /[^\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]/;
const CAPITALIZED_RE = new RegExp(`(?<!${WORD})(?<!^)[A-Z][a-z]+`, "gu");
const ACRONYM_RE = new RegExp(`(?<!${WORD})[A-Z]{2,}(?!${WORD})`, "gu");
const NUMBER_RE = new RegExp(`(?<!${WORD})\\p{Nd}+(?!${WORD})`, "gu");
const PUNCT_RE = /[,;:()\-—]/g;
const MATH_RE = new RegExp(`[=+\\-*/^%]|(?<!${WORD})\\p{Nd}+(?!${WORD})`, "gu");
const ASCII_RE = /^[\x00-\x7f]*$/;

function count(re, text) {
  let n = 0;
  for (const _ of text.matchAll(re)) n++;
  return n;
}

function syllables(word) {
  const lower = word.toLowerCase();
  let n = count(VOWELS_RE, lower);
  if (lower.endsWith("e") && n > 1) n -= 1;
  return Math.max(n, 1);
}

function stripAccentsFactory(ranges) {
  const starts = [];
  const ends = [];
  for (let i = 0; i < ranges.length; i += 2) {
    starts.push(ranges[i]);
    ends.push(ranges[i] + ranges[i + 1] - 1);
  }
  const isCombining = (cp) => {
    let lo = 0;
    let hi = starts.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (cp < starts[mid]) hi = mid - 1;
      else if (cp > ends[mid]) lo = mid + 1;
      else return true;
    }
    return false;
  };
  return (text) => {
    if (ASCII_RE.test(text)) return text;
    let out = "";
    for (const ch of text.normalize("NFKD")) {
      if (!isCombining(ch.codePointAt(0))) out += ch;
    }
    return out;
  };
}

export function loadRouter(model) {
  const { tf } = model;
  const index = new Map(model.vocab.map((term, i) => [term, i]));
  const [nMin, nMax] = tf.ngram;
  const stripAccents = tf.accents === "unicode" ? stripAccentsFactory(tf.combining) : (t) => t;
  const levelOf = new Map();
  for (const [level, words] of Object.entries(model.bloom)) {
    for (const w of words) levelOf.set(w, Number(level));
  }
  const reasoning = new Set();
  for (const level of ["4", "5", "6"]) for (const w of model.bloom[level]) reasoning.add(w);
  const constraint = new Set(model.constraint);
  const wh = new Set(model.wh);
  const tiers = model.tiers;
  const largestEnergyJ = tiers[tiers.length - 1].j;
  const nVocab = model.vocab.length;

  function features(text) {
    const words = text.match(WORDS_RE) || [];
    const low = words.map((w) => w.toLowerCase());
    const n = Math.max(words.length, 1);
    const sentences = Math.max(text.split(SENTENCE_SPLIT_RE).filter((s) => NON_SPACE_RE.test(s)).length, 1);
    const syl = words.map(syllables);
    const sylTotal = syl.reduce((a, b) => a + b, 0);
    const fk = 0.39 * (n / sentences) + 11.8 * (sylTotal / n) - 15.59;
    const entities = count(CAPITALIZED_RE, text) + count(ACRONYM_RE, text) + count(NUMBER_RE, text);
    let bloom = 0;
    let reason = 0;
    let constr = 0;
    let wh_ = 0;
    for (const w of low) {
      bloom = Math.max(bloom, levelOf.get(w) || 0);
      if (reasoning.has(w)) reason++;
      if (constraint.has(w)) constr++;
      if (wh.has(w)) wh_++;
    }
    return [
      Math.log1p(n),
      fk,
      syl.filter((s) => s >= 3).length / n,
      count(PUNCT_RE, text) / n,
      entities / n,
      bloom,
      reason,
      constr,
      wh_,
      Math.min(count(MATH_RE, text), 10),
    ];
  }

  function tokens(text) {
    let doc = tf.lower ? text.toLowerCase() : text;
    doc = stripAccents(doc);
    const base = doc.match(TOKEN_RE) || [];
    const out = [];
    for (let n = nMin; n <= nMax; n++) {
      for (let i = 0; i + n <= base.length; i++) {
        out.push(n === 1 ? base[i] : base.slice(i, i + n).join(" "));
      }
    }
    return out;
  }

  function difficulty(prompt) {
    const text = prompt || "";
    const counts = new Map();
    for (const term of tokens(text)) {
      const i = index.get(term);
      if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
    }
    let sumSq = 0;
    const weights = [];
    for (const [i, c] of counts) {
      const tfv = tf.sublinear ? 1 + Math.log(c) : c;
      const w = tfv * model.idf[i];
      weights.push([i, w]);
      sumSq += w * w;
    }
    const norm = tf.norm === "l2" && sumSq > 0 ? Math.sqrt(sumSq) : 1;
    let total = model.b;
    for (const [i, w] of weights) total += (w / norm) * model.coef[i];
    const f = features(text);
    for (let k = 0; k < f.length; k++) {
      total += ((f[k] - model.fmean[k]) / model.fscale[k]) * model.fcoef[k];
    }
    return total;
  }

  function score(prompt) {
    const d = difficulty(String(prompt ?? "").slice(0, MAX_PROMPT_CHARS));
    let tier = 0;
    for (const cut of model.cuts) if (d >= cut) tier++;
    const energyJ = tiers[tier].j;
    const savedJ = largestEnergyJ - energyJ;
    return {
      difficulty: d,
      tier,
      model: tiers[tier].m,
      energyJ,
      largestEnergyJ,
      savedJ,
      savedPct: (savedJ / largestEnergyJ) * 100,
    };
  }

  return { score, features, vocabSize: nVocab };
}
