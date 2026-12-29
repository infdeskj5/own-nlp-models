// stdin: one sentence per line. stdout, per line: JSON {"v": [reading per character], "w": [word length per character]}.
// Options are the ones the app uses (PinyinPro.kt): citation tones, no sandhi.
// Usage: node pinyin_pro_batch.js <folder with node_modules> [dictionary of @pinyin-pro/data, e.g. complete]
const path = require("path");
const load = (m) => require(require.resolve(m, { paths: [path.resolve(process.argv[2])] }));
const P = load("pinyin-pro");
if (process.argv[3]) {
  const d = load("@pinyin-pro/data/" + process.argv[3]);
  P.addDict(d.default || d);
}
const TONES = { "̄": 1, "́": 2, "̌": 3, "̀": 4 };
function numbered(p) {
  let tone = 5, out = "";
  for (const c of p.normalize("NFD")) {
    if (TONES[c]) tone = TONES[c];
    else out += c;
  }
  return out.normalize("NFC").replace("ü", "v") + tone;
}
for (const text of require("fs").readFileSync(0, "utf8").split(/\r?\n/)) {
  if (!text) continue;
  const v = Array(text.length).fill(null), w = Array(text.length).fill(1);
  let at = 0;
  for (const e of P.pinyin(text, { type: "all", toneSandhi: false, nonZh: "consecutive" })) {
    const i = text.indexOf(e.origin, at);
    if (i < 0) continue;
    if (e.isZh && e.origin.length === 1) v[i] = numbered(e.pinyin);
    at = i + e.origin.length;
  }
  at = 0;
  for (const word of P.segment(text, { format: P.OutputFormat.ZhArray })) {
    for (let k = 0; k < word.length; k++) w[at + k] = word.length;
    at += word.length;
  }
  console.log(JSON.stringify({ v, w }));
}
