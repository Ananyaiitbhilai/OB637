/*
 * The model behind "The Iron Cage Gets an Assistant", in JavaScript.
 *
 * This is a line-by-line port of assistant_abm.py (teams and partial carry-over
 * are left out). It uses its own random numbers, so a single run differs from
 * the Python run with the same seed. Averages over runs agree with Python to
 * about 0.01 (see tests/compare_js_python.py).
 */
(function (root) {
  "use strict";

  var DEFAULTS = {
    K: 20, n: 30, alpha: 0.10, sigma: 0.02, m: 3, tau: 0.03, p: 0.3, lam: 10, spread: 0.45,
    a0: 0.5, settle_half: 0,
    cw_share: 0, cw_learn: 0, cw_forget: 0, cw_start: 2000, cw_copied: 1, cw_judged: 1,
    pa_rely: 0, pa_base: "default", pa_learn: 0, pa_forget: 0, pa_handover: "portable", pa_start: 2000,
    novice_alignment: 1,
    T: 5000, every: 10, switch_at: 0, switch_to: null, stat_from: -1, seed: 0
  };

  function makeRng(seed) {
    var a = (seed * 2654435761 + 12345) >>> 0;
    var spare = null;
    function u() {                      // mulberry32
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    function normal() {                 // Box-Muller
      if (spare !== null) { var s = spare; spare = null; return s; }
      var r = Math.sqrt(-2 * Math.log(1 - u())), th = 2 * Math.PI * u();
      spare = r * Math.sin(th);
      return r * Math.cos(th);
    }
    return { u: u, normal: normal };
  }

  function clip(x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }

  function run(settings) {
    var par = Object.assign({}, DEFAULTS, settings);
    var sw = par.switch_to;
    var rng = makeRng(par.seed), u = rng.u;
    var K = par.K, n = par.n, N = K * n, m = par.m;
    var S = new Float64Array(K), k, i, j, idx;
    for (k = 0; k < K; k++) S[k] = 0.5 - par.spread + (2 * par.spread) * k / (K - 1);
    var Smean = 0.5, Svar = 0;
    for (k = 0; k < K; k++) Svar += (S[k] - Smean) * (S[k] - Smean);
    var Ssd = Math.sqrt(Svar / K);

    var nAI = Math.round(par.cw_share * n), nH = n - nAI;
    var e = new Float64Array(N), eNew = new Float64Array(N), age = new Float64Array(N);
    var origin = new Uint8Array(N);             // 0 founder, 1 novice, 2 experienced
    var b = new Float64Array(N), base = new Float64Array(N);
    var firmBase = new Float64Array(K), novStart = new Float64Array(K);
    for (k = 0; k < K; k++) {
      firmBase[k] = par.pa_base === "default" ? par.a0 : S[k];
      novStart[k] = 0.5 + par.novice_alignment * (S[k] - 0.5);
      for (i = 0; i < n; i++) {
        idx = k * n + i;
        e[idx] = i < nAI ? par.a0 : S[k];
        b[idx] = firmBase[k]; base[idx] = firmBase[k];
      }
    }
    var hasPa = par.pa_rely > 0;
    var snapE = new Float64Array(N), snapAge = new Float64Array(N), snapB = new Float64Array(N), snapBase = new Float64Array(N);
    var leave = new Uint8Array(N), w = new Float64Array(n);
    var statFrom = par.stat_from < 0 ? par.T - 1000 : par.stat_from;
    var exits = [0, 0, 0], personRounds = [0, 0, 0];
    var out = { t: [], D: [], G: [], within: [] };
    var means = new Float64Array(K);

    for (var t = 0; t < par.T; t++) {
      if (sw && t === par.switch_at) { par = Object.assign({}, par, sw); sw = null; }
      var cwOn = nAI > 0 && t >= par.cw_start, paOn = hasPa && t >= par.pa_start;
      var copied = cwOn && par.cw_copied > 0;
      var lo = (copied || nAI === 0) ? 0 : nAI, span = n - lo;
      var cwAdapts = nAI > 0 && (par.cw_learn > 0 || par.cw_forget > 0);
      var paAdapts = hasPa && (par.pa_learn > 0 || par.pa_forget > 0);
      var settle = par.settle_half > 0;

      // 1. practice
      for (k = 0; k < K; k++) {
        var off = k * n, peopleSum = 0;
        for (i = nAI; i < n; i++) {
          idx = off + i;
          peopleSum += e[idx];
          var sum = 0;
          for (j = 0; j < m; j++) {
            var pick = e[off + lo + Math.floor(u() * span)];
            sum += (paOn && u() < par.pa_rely) ? b[idx] : pick;
          }
          var step = par.alpha * (sum / m - e[idx]) + par.sigma * rng.normal();
          if (settle) step *= Math.pow(0.5, age[idx] / par.settle_half);
          eNew[idx] = clip(e[idx] + step);
        }
        var ai = e[off];
        if (cwAdapts && cwOn) ai = clip(ai + par.cw_learn * (peopleSum / nH - ai) + par.cw_forget * (par.a0 - ai));
        for (i = 0; i < nAI; i++) eNew[off + i] = ai;
      }
      if (paAdapts && paOn) {
        for (idx = 0; idx < N; idx++) b[idx] += par.pa_learn * (e[idx] - b[idx]) + par.pa_forget * (base[idx] - b[idx]);
      }
      var tmp = e; e = eNew; eNew = tmp;

      // 2. exit
      var anyLeave = false, wAI = cwOn ? par.cw_judged : 0;
      for (k = 0; k < K; k++) {
        off = k * n;
        var sw_ = nAI * wAI + nH, swe = 0, wsum = 0;
        for (i = 0; i < n; i++) swe += (i < nAI ? wAI : 1) * e[off + i];
        for (i = nAI; i < n; i++) {
          var others = (swe - e[off + i]) / (sw_ - 1);
          w[i] = Math.exp(par.lam * Math.abs(e[off + i] - others));
          wsum += w[i];
        }
        var wPeople = wsum / nH;
        for (i = nAI; i < n; i++) {
          idx = off + i;
          var goes = u() < Math.min(1, par.tau * w[i] / wPeople);
          leave[idx] = goes ? 1 : 0;
          if (goes) anyLeave = true;
          if (t >= statFrom) { personRounds[origin[idx]]++; if (goes) exits[origin[idx]]++; }
        }
      }

      // 3. hiring
      if (anyLeave) {
        snapE.set(e); snapAge.set(age); snapB.set(b); snapBase.set(base);
        for (k = 0; k < K; k++) {
          for (i = nAI; i < n; i++) {
            idx = k * n + i;
            if (!leave[idx]) continue;
            var experienced = u() < par.p, from = -1;
            if (experienced) {
              var other = (k + 1 + Math.floor(u() * (K - 1))) % K;
              from = other * n + nAI + Math.floor(u() * nH);
              e[idx] = snapE[from]; age[idx] = snapAge[from]; origin[idx] = 2;
            } else {
              e[idx] = novStart[k]; age[idx] = 0; origin[idx] = 1;
            }
            if (paOn && par.pa_handover !== "inherited") {
              if (par.pa_handover === "portable" && experienced) { b[idx] = snapB[from]; base[idx] = snapBase[from]; }
              else { b[idx] = firmBase[k]; base[idx] = firmBase[k]; }
            }
          }
        }
      }
      for (idx = 0; idx < N; idx++) age[idx] += 1;

      if (t % par.every === 0 || t === par.T - 1) {
        var grand = 0, within = 0;
        for (k = 0; k < K; k++) {
          var s1 = 0, s2 = 0;
          for (i = nAI; i < n; i++) { var x = e[k * n + i]; s1 += x; s2 += x * x; }
          means[k] = s1 / nH; grand += means[k];
          within += Math.sqrt(Math.max(0, s2 / nH - means[k] * means[k]));
        }
        grand /= K;
        var cov = 0, varM = 0;
        for (k = 0; k < K; k++) { cov += (means[k] - grand) * (S[k] - Smean); varM += (means[k] - grand) * (means[k] - grand); }
        if (t % par.every === 0) {
          out.t.push(t); out.D.push(cov / Svar); out.G.push(Math.sqrt(varM / K) / Ssd); out.within.push(within / K);
        }
      }
    }
    var rounds = personRounds[0] + personRounds[1] + personRounds[2];
    out.S = Array.from(S);
    out.firmMeans = Array.from(means);
    out.share_experienced = rounds ? personRounds[2] / rounds : NaN;
    out.exit_novice = personRounds[1] ? exits[1] / personRounds[1] : NaN;
    out.exit_experienced = personRounds[2] ? exits[2] / personRounds[2] : NaN;
    return out;
  }

  /* Equation 6: long-run D with random exit. kind is "none", "kept" or "moves". */
  function predicted(par, kind) {
    var q = kind === "none" ? 0 : par.q, l = par.learn;
    var g = kind === "kept" ? (l > 0 ? 1 : 0) : (l > 0 ? l / (l + par.tau) : 0);
    return par.tau * (1 - par.p) / (par.alpha * q * (1 - g) + par.tau);
  }

  root.IronCage = { DEFAULTS: DEFAULTS, run: run, predicted: predicted };
})(typeof window !== "undefined" ? window : globalThis);

if (typeof module !== "undefined" && module.exports) module.exports = globalThis.IronCage;
