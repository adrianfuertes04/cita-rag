"use strict";
const $ = (id) => document.getElementById(id);
function fail(e) {
  $("err").textContent = e.message;
  $("err").hidden = false;
}
window.addEventListener("unhandledrejection", (e) => fail(e.reason));
async function api(url, body) {
  $("err").hidden = true;
  const r = await fetch(
    url,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!r.ok) {
    let msg = await r.json().catch(() => ({}));
    throw Error(
      typeof msg.detail === "string"
        ? msg.detail
        : "Request failed (" + r.status + "). Check your input.",
    );
  }
  return r.json();
}

let catalog,
  doc = "",
  mode = "semantic",
  last,
  version = 0;
const methods = {
  semantic:
    "Multilingual E5 encodes meaning in 384 dimensions. Cosine similarity ranks the passages.",
  lexical:
    "TF-IDF compares character sequences of 3 to 5 letters. Accents are normalized.",
  hybrid:
    "Reciprocal rank fusion combines lexical and semantic positions with equal weight and k = 10.",
};
for (let i = 0; i < 34; i++) {
  let x = i * 7.2;
  $("art").innerHTML +=
    '<path d="M' +
    x +
    " 173 Q" +
    (10 + x) +
    " " +
    (140 - i * 4) +
    " " +
    (118 + x * 0.61) +
    " " +
    (34 + i * 2.7) +
    " T" +
    (320 + x * 0.6) +
    ' 173" stroke="' +
    (i < 22 ? "#34644e" : "#c5784d") +
    '" stroke-width="1.5" fill="none"/>';
}
function render(index) {
  const { candidates, status, source, answer, retrieval_ms, total_ms, count } =
    last;
  $("count").textContent =
    count + " passages · " + (doc ? "Custom text" : "Spanish · Demo");
  $("results").innerHTML =
    '<div class="row"><h2>Evidence</h2><code>' +
    retrieval_ms +
    " ms retrieval · " +
    total_ms +
    " ms total</code></div>";
  if (!candidates.length) {
    $("results").append("No matching passage. Try a different query.");
    return;
  }
  if (status === "abstained")
    $("results").insertAdjacentHTML(
      "beforeend",
      "<p>Qwen3 abstained. The search matches below are unconfirmed.</p>",
    );
  const selected = candidates[index];
  const box = document.createElement("div");
  box.className = "quote";
  box.innerHTML =
    '<div class="row"><small>' +
    (source === selected.key ? "QWEN3 SELECTION" : "SEARCH MATCH") +
    " &nbsp; / &nbsp; " +
    selected.key.toUpperCase() +
    '</small><button id="copy">Copy quote ⧉</button></div><blockquote></blockquote><code></code>';
  box.querySelector("blockquote").textContent = selected.text;
  box.querySelector("code").textContent =
    (selected.span ? "Characters " + selected.span.join("–") + " · " : "") +
    "TF-IDF " +
    selected.lexical.toFixed(3) +
    (selected.semantic === null
      ? ""
      : "  /  E5 " + selected.semantic.toFixed(3));
  $("results").append(box);
  $("copy").onclick = async () => {
    await navigator.clipboard.writeText(selected.text);
    $("copy").textContent = "Copied ✓";
  };
  if (answer)
    $("results").insertAdjacentHTML(
      "beforeend",
      "<p>Model-selected passages can be irrelevant. Check the original wording before relying on them.</p>",
    );
  $("results").insertAdjacentHTML(
    "beforeend",
    '<div class="row"><small>RANKED PASSAGES</small><small>SCORE</small></div>',
  );
  candidates.forEach((v, i) => {
    let b = document.createElement("button");
    b.className = "source " + (index === i ? "selected" : "");
    b.innerHTML =
      "<code>0" +
      (i + 1) +
      "</code><span><b>" +
      v.key +
      "</b></span><code>" +
      v.score.toFixed(3) +
      "</code>";
    b.querySelector("span").append(document.createTextNode(v.text));
    b.onclick = () => render(i);
    $("results").append(b);
  });
}
async function run() {
  if (!$("search").reportValidity()) return;
  const id = ++version;
  $("run").disabled = true;
  $("results").textContent = "Searching passages…";
  try {
    let response = await api("/search", {
      question: $("q").value,
      document: doc,
      mode,
      verify: $("verify").checked,
    });
    if (id !== version) return;
    last = response;
    render(
      Math.max(
        0,
        last.candidates.findIndex((h) => h.key === last.source),
      ),
    );
  } catch (e) {
    if (id === version)
      $("results").textContent =
        e.message + " — Turn off cross-check to search without Qwen3.";
  } finally {
    if (id === version) $("run").disabled = false;
  }
}
function toggle(on) {
  $("bench").hidden = on;
  $("studio").hidden = !on;
  $("explore").classList.toggle("on", on);
  $("eval").classList.toggle("on", !on);
}
function benchmark() {
  if ($("lang").value === "scale") {
    $("description").textContent =
      "SciFact · 300 queries against 5,183 titles only. Bars show mean recall at 10 with query bootstrap intervals. This excludes the abstracts.";
    $("scores").replaceChildren();
    $("cases").replaceChildren();
    for (const [name, metrics] of Object.entries(catalog.scale.models)) {
      const r = metrics["recall@10"],
        percent = (v) => (v * 100).toFixed(1) + "%";
      $("scores").insertAdjacentHTML(
        "beforeend",
        '<div class="row"><b>' +
          name.toUpperCase() +
          "</b><code>Recall " +
          percent(r.mean) +
          " · 95% CI " +
          r.ci95.map(percent).join(" – ") +
          " · MRR@10 " +
          metrics["mrr@10"].mean.toFixed(3) +
          '</code></div><div class="bar"><div style="width:' +
          percent(r.mean) +
          '"></div></div>',
      );
    }
    return;
  }
  $("description").textContent =
    "Recall on answerable questions against Spanish sources. Bars show first-place matches. Select a query to inspect its sources.";
  const rows = catalog.benchmark.filter((r) => r.language === $("lang").value);
  $("scores").replaceChildren();
  $("cases").replaceChildren();
  for (const key of Object.keys(methods)) {
    let n = rows.filter((r) => r[key][0] === r.gold).length,
      k = rows.filter((r) => r[key].includes(r.gold)).length;
    $("scores").insertAdjacentHTML(
      "beforeend",
      '<div class="row"><b>' +
        key.toUpperCase() +
        "</b><code>Top 1 · " +
        n +
        "/" +
        rows.length +
        " &nbsp; Top 3 · " +
        k +
        "/" +
        rows.length +
        '</code></div><div class="bar"><div style="width:' +
        (100 * n) / rows.length +
        '%"></div></div>',
    );
  }
  rows.forEach((r) => {
    let b = document.createElement("button");
    b.textContent = r.question + "  ·  " + r.gold;
    b.onclick = () => {
      toggle(true);
      reset(r.question);
    };
    $("cases").append(b);
  });
}
function reset(q) {
  doc = "";
  $("collection").textContent = "Campus library";
  $("reset").hidden = true;
  $("examples").hidden = false;
  $("file").value = "";
  $("q").value = q;
  run();
}
async function init() {
  catalog = await api("/catalog");
  if (!catalog.semantic) {
    mode = "lexical";
    $("q").value = "¿Dónde devuelvo los libros?";
  }
  function modes() {
    for (const b of $("modes").children) {
      b.classList.toggle("active", mode === b.value);
      b.disabled = !catalog.semantic && b.value !== "lexical";
      b.onclick = () => {
        mode = b.value;
        modes();
        run();
      };
    }
    $("method").textContent = methods[mode];
  }
  modes();
  benchmark();
  $("lang").onchange = benchmark;
  $("explore").onclick = () => toggle(true);
  $("eval").onclick = () => toggle(false);
  $("search").onsubmit = (e) => {
    e.preventDefault();
    run();
  };
  $("verify").onchange = run;
  for (const q of [
    "Where can I return a book after hours?",
    "¿Cuánto cuesta imprimir en color?",
    "How long may I book a study room for?",
  ]) {
    let b = document.createElement("button");
    b.textContent = q;
    b.onclick = () => {
      $("q").value = q;
      run();
    };
    $("examples").append(b);
  }
  $("upload").onclick = () => $("file").click();
  $("reset").onclick = () => reset("¿Cuánto cuesta imprimir en color?");
  $("file").onchange = async () => {
    const file = $("file").files[0];
    if (!file) return;
    if (file.size > 96000) throw Error("Document too large");
    const text = await file.text();
    if (!text.trim() || text.length > 24000)
      throw Error("Select a nonempty file under 24,000 characters");
    version++;
    doc = text;
    $("collection").textContent = file.name;
    $("reset").hidden = false;
    $("examples").hidden = true;
    $("q").value = "";
    $("q").placeholder = "Ask about this document";
    $("results").textContent = "Document ready. Enter a question.";
    $("count").textContent = text.length + " characters";
    $("run").disabled = false;
    $("q").focus();
  };
  await run();
}
init();
