// Runs the JavaScript model on the main conditions and prints long-run D and G.
// Compare with the Python numbers in results/REPORT.md:  node tests/compare_js_python.js
const M = require("../docs/model.js");
const A = 2000, AI = { cw_start: A, pa_start: A };
const cases = {
  "no AI (paper D 0.86)": {},
  "AI coworker, never learns (0.35)": { cw_share: 0.2 },
  "AI coworker, learns (0.86)": { cw_share: 0.2, cw_learn: 0.03 },
  "AI assistant, never learns (0.40)": { pa_rely: 0.2 },
  "AI assistant, learns, moves with the person (0.61)": { pa_rely: 0.2, pa_learn: 0.03, pa_handover: "portable" },
  "AI assistant, learns, handed on (0.87)": { pa_rely: 0.2, pa_learn: 0.03, pa_handover: "inherited" },
  "AI assistant, learns, new one for each hire (0.60)": { pa_rely: 0.2, pa_learn: 0.03, pa_handover: "fresh" },
  "random exit, moves with the person (0.52)": { lam: 0, pa_rely: 0.2, pa_learn: 0.03 },
  "70% experienced, settle early, coworker never learns then switched off (0.06)":
    { p: 0.7, settle_half: 3, cw_share: 0.2, T: 8000, switch_at: 4000, switch_to: { cw_judged: 0, cw_copied: 0 } },
  "70% experienced, settle early, no AI (0.83)": { p: 0.7, settle_half: 3, T: 8000 },
};
const seeds = Number(process.argv[2] || 4);
for (const [name, kw] of Object.entries(cases)) {
  let d = 0, g = 0, sh = 0;
  for (let s = 0; s < seeds; s++) {
    const r = M.run(Object.assign({}, AI, kw, { seed: s }));
    const T = (kw.T || 5000), keep = r.t.map((t, i) => (t >= T - 1000 ? i : -1)).filter((i) => i >= 0);
    d += keep.reduce((a, i) => a + r.D[i], 0) / keep.length;
    g += keep.reduce((a, i) => a + r.G[i], 0) / keep.length;
    sh += r.share_experienced;
  }
  console.log(`D ${(d / seeds).toFixed(3)}  G ${(g / seeds).toFixed(3)}  experienced ${(sh / seeds).toFixed(2)}  | ${name}`);
}
