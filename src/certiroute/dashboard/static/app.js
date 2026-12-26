"use strict";
const byId = id => document.getElementById(id);
const percent = (n, digits = 2, exact = null) => {
  if (typeof exact === "string") {
    const parts = /^(-?\d+)\/(\d+)$/.exec(exact);
    if (parts) {
      const numerator = Number(parts[1]);
      const denominator = Number(parts[2]);
      const scaled = numerator * 100;
      if (Number.isSafeInteger(numerator) && Number.isSafeInteger(denominator)
          && Number.isSafeInteger(scaled) && denominator !== 0) {
        return `${fixed(scaled / denominator, digits)}%`;
      }
    }
  }
  // A binary-exact ratio has no sidecar, so half-even the float product.
  return `${fixed(100 * n, digits)}%`;
};
// Python formats the nearest binary64 value with half-to-even. toFixed rounds half away from zero.
const fixed = (value, digits) => {
  if (!Number.isFinite(value)) return Number(value).toString();
  const negative = value < 0 || Object.is(value, -0);
  const buffer = new ArrayBuffer(8);
  const view = new DataView(buffer);
  view.setFloat64(0, Math.abs(value));
  const bits = view.getBigUint64(0);
  const biased = Number((bits >> 52n) & 0x7ffn);
  const fractionBits = bits & ((1n << 52n) - 1n);
  let numer;
  let exp;
  if (biased === 0) {
    numer = fractionBits;
    exp = 1074n;
  } else {
    numer = fractionBits | (1n << 52n);
    exp = BigInt(1075 - biased);
  }
  let denom = 1n;
  if (exp > 0n) denom = 1n << exp;
  else numer <<= -exp;
  const scale = 10n ** BigInt(digits);
  const scaled = numer * scale;
  let quot = scaled / denom;
  const rem = scaled % denom;
  if (rem * 2n > denom || (rem * 2n === denom && (quot & 1n) === 1n)) quot += 1n;
  const text = quot.toString().padStart(digits + 1, "0");
  const whole = digits === 0 ? text : text.slice(0, -digits);
  const body = digits === 0 ? whole : `${whole}.${text.slice(-digits)}`;
  return `${negative ? "-" : ""}${body}`;
};
const money = n => `$${fixed(n, 2)}`;
let data;
function text(id, value) { byId(id).textContent = value; }
function option(select, value, label) {
  const element = document.createElement("option"); element.value = value; element.textContent = label; select.append(element);
}
function card(row, title, model, label, featured, strongCost) {
  const element = document.createElement("article"); element.className = `card${featured ? " featured" : ""}`;
  // Structure is static; all result-derived content is assigned via textContent.
  element.innerHTML = '<div class="card-top"><h3></h3><span class="policy-label"></span></div><p class="model"></p><div class="quality"><b></b><span>quality</span></div><div class="small-metrics"><div><strong class="cost"></strong><span>est. cost / 1k requests</span></div><div><strong class="regret"></strong><span>mean clipped regret</span></div></div><div class="cost-track"><div class="cost-fill"></div></div><div class="cost-caption"><span>Cost vs strong-only</span><b></b></div>';
  const set = (selector, value) => { element.querySelector(selector).textContent = value; };
  set("h3", title); set(".policy-label", label); set(".model", model);
  set(".quality b", percent(row.quality, 2, row.quality_exact)); set(".cost", money(row.cost_per_1000)); set(".regret", percent(row.regret, 3, row.regret_exact));
  // The loader rounds the retained cost ratio times 100 once. The quotient of two
  // scaled float costs is only a fallback when that ratio is undefined.
  const share = row.cost_percent_of_strong;
  const retained = typeof share === "number";
  const relative = row.cost_per_1000 / strongCost;
  element.querySelector(".cost-fill").style.width = `${Math.min(100, retained ? share : relative * 100)}%`;
  set(".cost-caption b", `${retained ? fixed(share, 1) : fixed(relative * 100, 1)}%`);
  return element;
}
function render() {
  const epsilon = Number(byId("epsilon").value), size = Number(byId("calibration").value);
  const point = data.operating_points.find(r => r.epsilon === epsilon && r.calibration_size === size);
  if (!point) throw new Error("Selected operating point is unavailable.");
  const cheap = data.baselines.find(r => r.policy === "cheap-only");
  const strong = data.baselines.find(r => r.policy === "strong-only");
  text("hero-savings", percent(point.savings, 2, point.savings_exact));
  byId("cards").replaceChildren(
    card(cheap, "Cheap-only", data.provenance.models.cheap.split("/").pop(), "LOWEST COST", false, strong.cost_per_1000),
    card(strong, "Strong-only", data.provenance.models.strong, "REFERENCE", false, strong.cost_per_1000),
    card(point, "CertiRoute", "Learned score + calibrated threshold", "LEARNED + CRC", true, strong.cost_per_1000),
  );
  text("criterion", `Target ${percent(epsilon, 0)} · Measured regret ${percent(point.regret, 3, point.regret_exact)} · ${point.non_rejections}/${point.cell_count} training seeds meet non-rejection. This is not proof of validity; ${percent(point.fraction_exceeding_epsilon, 1, point.fraction_exceeding_epsilon_exact)} of individual splits exceed the target.`);
  const find = (direction, arm) => data.shift.find(r => r.direction === direction && r.arm === arm && r.epsilon === epsilon);
  const before = find("long-to-short", "shifted"), after = find("long-to-short", "target-recalibrated"), reverse = find("short-to-long", "shifted");
  text("shift-target", percent(epsilon, 0)); text("shift-before", percent(before.mean_regret, 3, before.mean_regret_exact)); text("shift-after", percent(after.mean_regret, 3, after.mean_regret_exact));
  text("shift-failure", before.non_rejection ? "Does not reject target" : "Exceeds target · statistically rejected");
  text("shift-recovery", after.mean_within_target ? "Empirical mean within target" : "Empirical mean above target");
  text("shift-note", `Separate study: ${data.shift_study.calibration_size} calibration + ${data.shift_study.test_size} test examples per group, ${data.shift_study.repeats.toLocaleString()} draws, one frozen router. Reverse transfer (short → long): ${percent(reverse.mean_regret, 3, reverse.mean_regret_exact)} regret and ${percent(reverse.mean_savings_vs_strong, 2, reverse.mean_savings_vs_strong_exact)} savings. Recalibration uses separate labeled target examples.`);
}
async function start() {
  try {
    const response = await fetch("/api/results", { cache: "no-store" });
    data = await response.json(); if (!response.ok) throw new Error(data.error || "Results unavailable.");
    data.epsilons.forEach(e => option(byId("epsilon"), e, percent(e, 0)));
    data.calibration_sizes.forEach(n => option(byId("calibration"), n, n));
    byId("epsilon").value = data.epsilons.includes(.05) ? .05 : data.epsilons[0];
    byId("calibration").value = data.calibration_sizes.includes(500) ? 500 : data.calibration_sizes.at(-1);
    text("example-count", data.provenance.examples.toLocaleString()); text("draw-count", data.provenance.draws.toLocaleString());
    text("seed-count", data.provenance.training_seeds); text("pricing-date", data.provenance.pricing_as_of);
    text("provenance", `Snapshot ${data.provenance.main_sha256.slice(0, 10)} · Shift ${data.provenance.shift_sha256.slice(0, 10)}`);
    render(); byId("content").hidden = false;
    for (const id of ["epsilon", "calibration"]) byId(id).addEventListener("change", () => { try { render(); } catch (error) { fail(error); } });
  } catch (error) { fail(error); }
  finally { byId("loading").hidden = true; }
}
function fail(error) { byId("content").hidden = true; byId("error").hidden = false; text("error", error.message || "Unable to load evaluation results."); }
start();
