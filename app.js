const $ = s => document.querySelector(s);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };

function showTab() {
  const id = (location.hash || "#predict").slice(1);
  const target = document.getElementById(id) ? id : "predict";
  document.querySelectorAll("section").forEach(s => s.classList.toggle("on", s.id === target));
  document.querySelectorAll("nav a").forEach(a => a.classList.toggle("on", a.hash === "#" + target));
  scrollTo(0, 0);
}
addEventListener("hashchange", showTab); showTab();

// Horizontal bar chart. signed=true draws negative values to the left of a centre line.
function bars(box, rows, {signed = false, digits = 3} = {}) {
  box.replaceChildren();
  const max = Math.max(...rows.map(r => Math.abs(r[1])), 1e-9);
  for (const [label, v] of rows) {
    const row = el("div", undefined, "bar"), track = el("div", undefined, "track"), fill = el("div", undefined, "fill" + (v < 0 ? " neg" : ""));
    const w = Math.abs(v) / max * (signed ? 50 : 100);
    fill.style.width = w + "%";
    fill.style.left = signed ? (v < 0 ? 50 - w : 50) + "%" : "0";
    track.append(fill); if (signed) track.append(el("div", undefined, "zero"));
    row.append(el("span", label), track, el("span", (signed && v > 0 ? "+" : "") + v.toFixed(digits)));
    box.append(row);
  }
}
function table(box, head, rows, bestIndex = -1) {
  const t = el("table"), tr = el("tr"); head.forEach(h => tr.append(el("th", h))); t.append(tr);
  rows.forEach((r, i) => { const line = el("tr", undefined, i === bestIndex ? "best" : ""); r.forEach(c => line.append(el("td", c))); t.append(line); });
  box.replaceChildren(t);
}
const showErrors = (box, list) => box.replaceChildren(...list.map(m => el("li", m)));
async function post(url, options) {
  try {
    const res = await fetch(url, {method: "POST", ...options}), data = await res.json();
    return res.ok ? data : {errors: data.errors || ["Request failed"]};
  } catch { return {errors: ["Could not reach the server. Is app.py running?"]}; }
}

// ---------- Predict (client-side validation first) ----------
const form = $("#wineForm");
function checkForm() {
  const errors = [];
  form.querySelectorAll("input").forEach(i => {
    const v = Number(i.value), bad = i.value.trim() === "" || !Number.isFinite(v) || v < Number(i.min) || v > Number(i.max);
    i.classList.toggle("bad", bad);
    if (bad) errors.push(`${i.dataset.label} must be between ${i.min} and ${i.max}`);
  });
  const free = form.elements["free sulfur dioxide"], total = form.elements["total sulfur dioxide"];
  if (!errors.length && Number(free.value) > Number(total.value)) errors.push("free sulfur dioxide cannot be more than total sulfur dioxide");
  return errors;
}
form.addEventListener("submit", async e => {
  e.preventDefault();
  const errors = checkForm(); showErrors($("#formErrors"), errors); $("#result").hidden = true;
  if (errors.length) return;
  const wine = {};
  form.querySelectorAll("input:not([name=base_price]):not([name=wine_age])").forEach(i => wine[i.name] = Number(i.value));
  const btn = form.querySelector("button[type=submit]"); btn.disabled = true;
  const d = await post("/predict", {headers: {"Content-Type": "application/json"}, body: JSON.stringify({wine, base_price: Number(form.elements.base_price.value), wine_age: Number(form.elements.wine_age.value)})});
  btn.disabled = false;
  if (d.errors) return showErrors($("#formErrors"), d.errors);
  $("#result").hidden = false;
  $("#score").textContent = d.score.toFixed(2);
  $("#verdict").textContent = d.good ? "Good (7 or above)" : "Not good (below 7)";
  $("#verdict").className = "tag" + (d.good ? " good" : "");
  $("#prob").textContent = `Classifier's "good" score: ${(d.good_score * 100).toFixed(1)} out of 100 (not a calibrated probability).`;
  $("#warnings").replaceChildren(...d.warnings.map(w => el("p", w, "warn")));
  $("#avg").textContent = d.explanation.average.toFixed(2);
  bars($("#shap"), d.explanation.contributions.map(c => [c.feature, c.value]), {signed: true});
  $("#ageYears").textContent = `${d.age.years} ${d.age.years === 1 ? "year" : "years"} old`;
  $("#ageLabel").textContent = `${d.age.label} (${d.age.passed} of ${d.age.total} rules met)`;
  $("#ageRules").replaceChildren(...d.age.checks.map(c => el("li", (c.passed ? "✔ " : "✘ ") + c.rule)));
  $("#price").textContent = "₹ " + d.price.estimate.toLocaleString("en-IN");
  $("#result").scrollIntoView({behavior: "smooth"});
});
form.addEventListener("reset", () => { $("#result").hidden = true; showErrors($("#formErrors"), []); form.querySelectorAll("input").forEach(i => i.classList.remove("bad")); });

// ---------- Batch upload ----------
$("#fileForm").addEventListener("submit", async e => {
  e.preventDefault();
  const f = $("#file").files[0], err = $("#fileErrors"); $("#fileResult").replaceChildren();
  if (!f || !f.name.toLowerCase().endsWith(".csv")) return showErrors(err, ["Choose a .csv file"]);
  if (f.size > 1000000) return showErrors(err, ["The file must be under 1 MB"]);
  const body = new FormData(); body.append("file", f);
  const d = await post("/predict-file", {body});
  showErrors(err, d.errors || []);
  if (d.results) table($("#fileResult"), ["Row", "Predicted score", "Class", "Good score / 100"],
    d.results.map((r, i) => [i + 1, r.score.toFixed(2), r.good ? "Good" : "Not good", (r.good_score * 100).toFixed(1)]));
});

// ---------- Report: graphs, models, importance ----------
fetch("/api/report").then(r => r.json()).then(R => {
  const D = R.data, f3 = v => v.toFixed(3);
  $("#summary").textContent = `${D.raw_rows} rows in the file, ${D.duplicates} duplicates removed, ${D.clean_rows} used: ${D.train} for training and ${D.test} for testing.`;
  bars($("#gQuality"), Object.entries(D.quality).map(([k, v]) => ["Score " + k, v]), {digits: 0});
  bars($("#gBalance"), [["Before: not good", D.before[0]], ["Before: good", D.before[1]], ["After: not good", D.after[0]], ["After: good", D.after[1]]], {digits: 0});
  bars($("#gCorr"), Object.entries(D.correlation).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])), {signed: true, digits: 2});
  const sel = $("#feature");
  Object.keys(D.by_quality).forEach(n => sel.append(el("option", n))); sel.value = "alcohol";
  const draw = () => bars($("#gFeature"), Object.keys(D.quality).map((q, i) => ["Score " + q, D.by_quality[sel.value][i]]));
  sel.onchange = draw; draw();

  table($("#regTable"), ["Model", "CV MAE (train)", "Test MAE", "Test RMSE", "Test R²", "Within ±1"],
    R.regression.map(m => [m.model, `${f3(m.cv_mae)} ± ${f3(m.cv_std)}`, f3(m.mae), f3(m.rmse), f3(m.r2), (m.within_one * 100).toFixed(1) + "%"]),
    R.regression.findIndex(m => m.model === R.best_regressor));
  bars($("#gMae"), R.regression.map(m => [m.model, m.mae]));
  const key = m => `${m.model}|${m.balanced ? "True" : "False"}`;
  table($("#clfTable"), ["Model", "Training data", "CV F1 (train)", "Test F1", "Precision", "Recall", "Accuracy"],
    R.classification.map(m => [m.model, m.balanced ? "Balanced" : "Original", f3(m.cv_f1), f3(m.f1), f3(m.precision), f3(m.recall), f3(m.accuracy)]),
    R.classification.findIndex(m => key(m) === R.best_classifier));
  bars($("#gF1"), R.classification.map(m => [`${m.model} (${m.balanced ? "balanced" : "original"})`, m.f1]));
  const c = R.matrices[R.best_classifier];
  table($("#matrix"), ["", "Predicted not good", "Predicted good"], [["Actually not good", c[0][0], c[0][1]], ["Actually good", c[1][0], c[1][1]]]);
  document.querySelectorAll(".bestReg").forEach(e => e.textContent = R.best_regressor);
  document.querySelectorAll(".bestClf").forEach(e => e.textContent = R.best_classifier.split("|")[0] + (R.best_classifier.endsWith("True") ? " (balanced)" : ""));

  const pick = $("#impModel");
  Object.keys(R.importance).forEach(n => pick.append(el("option", n))); pick.value = R.best_regressor;
  const imp = () => { const rows = R.importance[pick.value]; bars($("#gImp"), rows.map(d => [d.feature, d.value]), {signed: rows.some(d => d.value < 0), digits: 4});
    $("#top").textContent = `Most important feature for ${pick.value}: ${rows[0].feature}.`; };
  pick.onchange = imp; imp();
  document.body.dataset.ready = "1";
});
