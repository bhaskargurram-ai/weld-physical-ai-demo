/* Gin Copilot UI - vanilla JS, no build step. marked + DOMPurify come from the welding copilot's vendor dir. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
function h(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(SVG_TAGS.has(tag) ? "http://www.w3.org/2000/svg" : "http://www.w3.org/1999/xhtml", tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.setAttribute("class", v);
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(9)) if (c != null && c !== false) el.append(c.nodeType ? c : document.createTextNode(String(c)));
  return el;
}
const SVG_TAGS = new Set(["svg", "g", "line", "circle", "rect", "text", "path", "title", "polyline"]);
async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts,
    body: opts.body && typeof opts.body !== "string" ? JSON.stringify(opts.body) : opts.body });
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const md = (t) => (window.marked && window.DOMPurify) ? DOMPurify.sanitize(marked.parse(t || "", { gfm: true }))
  : esc(t).replace(/\n/g, "<br>");
const fmt = (v, d = 1) => (v == null || Number.isNaN(+v) ? "—" : Number(v).toFixed(d));
const pct = (v, d = 1) => (v == null ? "n/a" : `${(100 * v).toFixed(d)} %`);
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const lsGet = (k, d) => { try { return localStorage.getItem(k) ?? d; } catch { return d; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } };

const CLS = ["cotton", "plastic", "empty_tray", "hand"];
const CLS_L = { cotton: "Cotton", plastic: "Plastic", empty_tray: "Empty tray", hand: "Hand in view" };
const S = {
  tab: "flow", health: null, sources: null,
  cam: { cls: "", day: "", label: "hand", disagree: false, limit: 120 },
  vids: { data: null, sel: null },
  lint: { metric: "uniformity", by: "setup" },
  plastic: { by: "machine", type: "" },
  sessionId: null, busy: false, demo: [], demoDone: new Set(), loaded: {},
};

function clsEl(c, raw) {
  if (!c) return h("span", { class: "cls none", title: raw ? `raw label: ${raw}` : "no label" }, h("i"), raw && raw !== "ND" ? raw : "not determined");
  return h("span", { class: `cls ${c}` }, h("i"), CLS_L[c] || c);
}
function srcBadge(r) {
  if (!r) return null;
  const s = r.source;
  if (r.placeholder || s === "placeholder") return h("span", { class: "badge src-ph", title: "A labelled placeholder, NOT a model result" }, "PLACEHOLDER · not a model result");
  if (s === "heuristic-fallback") return h("span", { class: "badge src-heur", title: "Rule-based fallback, NOT Cosmos 3" }, "HEURISTIC · not Cosmos 3");
  if (s === "cosmos3-local" || s === "nim") return h("span", { class: "badge src-model", title: "Real Cosmos 3 output" }, `COSMOS 3 · ${s}`);
  if (s === "cache") return r.is_model ? h("span", { class: "badge src-cache", title: "Cached copy of a Cosmos 3 result" }, `CACHE · of ${r.origin}`)
    : h("span", { class: "badge src-heur", title: "Cached result whose origin is not a Cosmos 3 backend" }, `CACHE · origin ${r.origin || "unknown"}`);
  return h("span", { class: "badge neutral" }, s || "unknown source");
}
function licBadge(src) {
  if (!src) return null;
  return [h("span", { class: "badge neutral", title: src.attribution || "" }, src.license || "licence?"),
    src.internal_only ? h("span", { class: "badge internal", title: "CC BY-NC-ND: fine for this internal demo, must be dropped before any external use" }, "INTERNAL ONLY") : null];
}
function capBadge(m) {
  if (!m) return h("span", { class: "badge neutral" }, "caption model not recorded");
  if (/template/i.test(m)) return h("span", { class: "badge src-heur", title: "Built from the record's facts by gin.curate, not written by a vision-language model" }, `TEMPLATE caption · ${m}`);
  return h("span", { class: "badge src-model", title: "Caption written by Cosmos Curator's VLM" }, `Curator VLM · ${m}`);
}
function emptyState(title, text) { return h("div", { class: "empty-state" }, h("b", {}, title), text); }

/* ===================================================================== tabs & pipeline */
function showTab(name) {
  if (!document.getElementById(`tab-${name}`)) name = "flow";
  S.tab = name;
  $$(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
  lsSet("gin.tab", name);
  ({ flow: loadFlow, camera: loadCamera, videos: loadVideos, trials: loadTrials, chat: () => $("#chatInput").focus() }[name] || (() => {}))();
}
$$(".tab-btn").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
const STEP_TAB = { data: "trials", mosaico: "camera", curator: "videos", cosmos: "camera", copilot: "chat" };

async function loadHealth() {
  try {
    S.health = await api("/api/health");
  } catch (e) { $("#pipeline").textContent = `health: ${e.message}`; return; }
  const box = $("#pipeline");
  box.innerHTML = "";
  S.health.steps.forEach((s, i) => {
    if (i) box.append(h("div", { class: "arrow" }));
    box.append(h("div", { class: `stage-node ${s.status}`, title: `${s.detail}\nsource: ${s.source}`, onclick: () => showTab(STEP_TAB[s.id] || "flow") },
      h("span", { class: "num" }, `0${i + 1}`), h("span", { class: "st" }),
      h("div", { class: "txt" }, h("span", { class: "nm" }, s.name), h("span", { class: "dt" }, s.metric))));
  });
  $("#llmBadge").textContent = S.health.llm.backend === "claude" ? S.health.llm.label : "Chat: scripted (no LLM)";
}

/* ===================================================================== how it works */
const STEP_WHAT = {
  data: "Six public sources: USDA-ARS gin-stream camera images (hand-labelled), lint-cleaner and plastic-removal trial tables, a 1919 USDA film, USDA NRCS harvest clips and a 1948 educational film.",
  mosaico: "gin.mosaico ingests every camera day, test lot, trial run and video as a Mosaico sequence with typed topics (/gin/camera/label, /gin/lint_quality, /gin/plastic_trial, /video/frame…).",
  curator: "NVIDIA Cosmos Curator cuts the films and clips into shots, filters, captions them with its VLM and embeds them; camera frames go through the image path.",
  cosmos: "Cosmos 3 Reasoner classifies curated camera frames and describes video clips; the Generator renders what-ifs from real frames. Every result keeps its source.",
  copilot: "This app: Claude with tools over the same files (or scripted answers computed from them when there is no API key).",
};
async function loadFlow() {
  const box = $("#flow");
  let f, src;
  try { [f, src] = await Promise.all([api("/api/flow"), S.sources ? Promise.resolve(S.sources) : api("/api/sources")]); }
  catch (e) { box.innerHTML = ""; box.append(emptyState("Could not load the pipeline", e.message)); return; }
  S.sources = src;
  box.innerHTML = "";
  const wrap = h("div", { class: "flow-wrap" });
  wrap.append(h("p", { class: "flow-intro", html:
    "<b>GinWorld</b> runs the WeldWorld physical-AI chain on <b>real public cotton data</b>: real data → <b>Mosaico</b> → " +
    "<b>NVIDIA Cosmos Curator</b> → <b>NVIDIA Cosmos 3</b> → <b>Gin Copilot</b>. Every number below is counted live from the files " +
    "each step wrote; a step that has not run yet shows as empty instead of being filled in." }));
  const steps = h("div", { class: "flow-steps" });
  f.steps.forEach((s, i) => {
    const chips = s.id === "cosmos" && s.by_source ? h("div", { class: "chips" }, Object.entries(s.by_source).map(([k, n]) =>
      h("span", { class: `badge ${k === "cosmos3-local" || k === "nim" ? "src-model" : k === "cache" ? "src-cache" : k === "placeholder" ? "src-ph" : "src-heur"}` }, `${n} ${k}`))) : null;
    steps.append(h("div", { class: `fstep ${s.status}` },
      h("div", { class: "top" }, h("span", { class: "n" }, i + 1), h("span", { class: "nm" }, s.name), h("span", { class: `st ${s.status}`, title: s.status })),
      h("div", { class: "metric" }, s.metric), h("div", { class: "detail" }, s.detail), chips,
      h("div", { class: "what" }, STEP_WHAT[s.id] || ""),
      h("div", { class: "src" }, h("b", {}, "source: "), s.source)));
  });
  wrap.append(steps);

  // sources table + per-step facts
  const t = h("table", { class: "grid" }, h("tr", {}, h("th", {}, "Source"), h("th", {}, "Licence"), h("th", { class: "num" }, "Records"), h("th", {}, "Raw")));
  for (const s of src.sources) {
    t.append(h("tr", {}, h("td", {}, h("div", {}, s.short), h("div", { class: "dim" }, s.authors)),
      h("td", {}, licBadge(s)), h("td", { class: "num" }, s.records), h("td", {}, s.raw_present ? h("span", { class: "badge ok" }, "downloaded") : h("span", { class: "dim" }, "—"))));
  }
  const cam = f.camera, cur = f.curator, cs = f.cosmos.tasks;
  const facts = h("table", { class: "grid" },
    h("tr", {}, h("th", {}, "What"), h("th", { class: "num" }, "Count"), h("th", {}, "From")),
    [["Gin-camera frames (hand-labelled)", cam.n_frames, `${plural(cam.n_days, "camera day")} · generated/CAM_*`],
      ["Lint-cleaner test lots", f.kinds.lint_lot || 0, "generated/LOT_*"],
      ["Plastic-removal runs", f.kinds.plastic_run || 0, "generated/PLASTIC_RUN_*"],
      ["Video records", f.kinds.video || 0, "generated/VID_*"],
      ["Curated clips / frames kept", cur.available ? `${cur.kept}/${cur.total}` : "—", "curated/manifest.jsonl"],
      ["Cosmos 3 frame classifications", `${cs.classify.model}/${cs.classify.total}`, "model results / all (cache/gin)"],
      ["Cosmos 3 clip descriptions", `${cs.describe.model}/${cs.describe.total}`, "model results / all (cache/gin)"],
      ["Cosmos 3 what-ifs", `${cs.what_if.model}/${cs.what_if.total}`, `model results / all${cs.what_if.placeholder ? ` · ${cs.what_if.placeholder} placeholder` : ""}`],
    ].map(([a, b, c]) => h("tr", {}, h("td", {}, a), h("td", { class: "num" }, b), h("td", { class: "dim" }, c))));
  wrap.append(h("div", { class: "flow-grid2" },
    h("div", { class: "box" }, h("h3", {}, "Step 1 · the real data"), t),
    h("div", { class: "box" }, h("h3", {}, "Live counts"), facts,
      h("div", { class: "note" }, h("b", {}, "Golden rule: "), "only real data is shown. Cosmos results carry their source ",
        h("span", { class: "badge src-model" }, "COSMOS 3"), " ", h("span", { class: "badge src-cache" }, "CACHE"), " ",
        h("span", { class: "badge src-heur" }, "HEURISTIC"), " ", h("span", { class: "badge src-ph" }, "PLACEHOLDER"),
        "; only the first two are model output. When the data has no answer, the copilot says so."))));
  box.append(wrap);
}

/* ===================================================================== gin camera */
async function loadCamera() {
  const c = S.cam;
  const q = new URLSearchParams({ label: c.label, limit: c.limit });
  if (c.cls) q.set("cls", c.cls);
  if (c.day) q.set("day", c.day);
  if (c.disagree) q.set("disagree", c.label === "cosmos" ? "cosmos" : "usda");
  let r;
  try { r = await api(`/api/camera?${q}`); } catch (e) { $("#camGrid").innerHTML = ""; $("#camGrid").append(emptyState("Could not load frames", e.message)); return; }
  const sm = r.summary;
  $("#camKpis").innerHTML = "";
  $("#camKpis").append(...[[sm.n_frames, "hand-labelled frames"], [sm.n_images, "images on disk"], [sm.counts.plastic, "labelled plastic"], [sm.with_cosmos_model, "with Cosmos 3 label"]]
    .map(([v, l]) => h("div", { class: "kpi" }, h("div", { class: "v" }, v), h("div", { class: "l" }, l))));
  const segc = $("#camCls");
  segc.innerHTML = "";
  segc.append(h("button", { class: c.cls ? "" : "on", onclick: () => { c.cls = ""; loadCamera(); } }, h("span", {}, "All classes"),
    h("span", { class: "cnt", title: "images on disk / hand-labelled frames" }, `${sm.n_images} / ${sm.n_frames}`)));
  for (const k of CLS) segc.append(h("button", { class: c.cls === k ? "on" : "", onclick: () => { c.cls = k; loadCamera(); } },
    clsEl(k), h("span", { class: "cnt", title: "images on disk / hand-labelled frames" }, `${sm.image_counts[k]} / ${sm.counts[k]}`)));
  $$("#camLabel button").forEach((b) => b.classList.toggle("on", b.dataset.v === c.label));
  $("#camDisagree").checked = c.disagree;
  const days = $("#camDays");
  days.innerHTML = "";
  days.append(h("button", { class: `day ${c.day ? "" : "on"}`, onclick: () => { c.day = ""; loadCamera(); } }, "All days", h("span", { class: "dim" }, sm.n_images)));
  const dayList = sm.days.filter((d) => d.n_images || c.showAllDays);
  for (const d of dayList) {
    const bar = h("span", { class: "bar", title: CLS.map((k) => `${CLS_L[k]} ${d[k]}`).join(" · ") },
      CLS.filter((k) => d[k]).map((k) => h("i", { style: { flex: d[k], background: `var(--${{ cotton: "lint", plastic: "c2", empty_tray: "c1", hand: "c3" }[k]})` } })));
    days.append(h("button", { class: `day ${c.day === d.day ? "on" : ""} ${d.n_images ? "" : "noimg"}`, title: `${d.n_images} images on disk of ${d.n} labelled frames`,
      onclick: () => { c.day = d.day; loadCamera(); } }, d.day, h("span", { style: { display: "flex", gap: "6px", alignItems: "center" } }, bar, h("span", { class: "dim" }, d.n_images))));
  }
  const hidden = sm.days.length - dayList.length;
  if (hidden > 0 || c.showAllDays) days.append(h("button", { class: "btn small", style: { marginTop: "6px" }, onclick: () => { c.showAllDays = !c.showAllDays; loadCamera(); } },
    c.showAllDays ? "Hide days without images" : `+ ${hidden} days with labels only (no images on disk)`));
  if (!sm.n_days) days.append(h("div", { class: "dim" }, "no camera days loaded"));
  const desc = [c.cls ? `${{ hand: "hand label", usda: "USDA model", cosmos: "Cosmos 3" }[c.label]} = ${CLS_L[c.cls]}` : "", c.day, c.disagree ? "disagreements only" : ""].filter(Boolean).join(" · ");
  $("#camCount").textContent = `${r.total} images${desc ? " · " + desc : ""}` + (r.matching_without_image ? ` · ${r.matching_without_image} more matching frames have labels but no image on disk` : "");
  const grid = $("#camGrid");
  grid.innerHTML = "";
  if (!sm.n_frames) grid.append(emptyState("No gin-camera frames loaded", "generated/ has no CAM_* records yet (gin.fetch + gin.mosaico ingest)."));
  else if (!r.frames.length) grid.append(emptyState("No image to show", c.label === "cosmos" && !sm.with_cosmos
    ? "No frame has a Cosmos 3 classification yet, so there is nothing to filter on the Cosmos label."
    : r.matching_without_image ? `${r.matching_without_image} frames match (${desc || "this filter"}) but their images are not on disk: only the labels were ingested. Fetch more images with python -m gin.fetch --max-images N.`
    : `The loaded data has no frame with ${desc || "this filter"}.`));
  for (const f of r.frames) grid.append(frameCard(f));
  if (r.total > r.frames.length) grid.append(h("div", { class: "more" }, h("button", { class: "btn small", onclick: () => { c.limit += 120; loadCamera(); } }, `Show more (${r.total - r.frames.length} left)`)));
  if (!S.loaded.eval) loadEval();
}
$$("#camLabel button").forEach((b) => b.addEventListener("click", () => { S.cam.label = b.dataset.v; loadCamera(); }));
$("#camDisagree").addEventListener("change", (e) => { S.cam.disagree = e.target.checked; loadCamera(); });

function frameCard(f) {
  const cos = f.cosmos;
  const mism = (f.usda && f.hand && f.usda !== f.hand) || (cos && cos.class && f.hand && cos.class !== f.hand);
  return h("div", { class: `fcard ${mism ? "mismatch" : ""}` },
    h("img", { src: f.url, loading: "lazy", alt: `${CLS_L[f.hand] || "frame"} ${f.image}`, onclick: () => lightbox(f) }),
    h("div", { class: "labs" },
      h("span", { class: "k" }, "Hand"), h("span", { class: "v" }, clsEl(f.hand, f.hand_raw)),
      h("span", { class: "k" }, "USDA"), h("span", { class: "v", title: "USDA authors' model (PRED_CLASS)" }, clsEl(f.usda, f.usda_raw)),
      h("span", { class: "k" }, "Cosmos"), h("span", { class: "v" }, cos ? [cos.class ? clsEl(cos.class, cos.class_raw) : h("span", { class: "dim" }, "no model output"), srcBadge(cos)]
        : h("span", { class: "dim" }, "not classified yet"))),
    h("div", { class: "meta", title: f.image }, `${f.time || f.day} · ${f.image}`));
}
function lightbox(f) {
  $("#lbImg").src = f.url;
  const c = $("#lbCap");
  c.innerHTML = "";
  c.append(h("span", {}, f.image), h("span", {}, "hand: ", clsEl(f.hand, f.hand_raw)), h("span", {}, "USDA: ", clsEl(f.usda, f.usda_raw)),
    f.cosmos ? h("span", {}, "Cosmos 3: ", clsEl(f.cosmos.class), " ", srcBadge(f.cosmos)) : null);
  $("#lightbox").classList.remove("hidden");
}
$("#lightbox").addEventListener("click", () => $("#lightbox").classList.add("hidden"));

function cmTable(m, title, note) {
  const total = m.n || 1;
  const t = h("table", { class: "cm" });
  t.append(h("tr", {}, h("th", { class: "rowh axis" }, "hand ↓ / pred →"), m.cols.map((c) => h("th", {}, c === "none" ? "ND" : (CLS_L[c] || c).split(" ")[0]))));
  m.classes.forEach((r, i) => {
    const row = m.matrix[i];
    const rs = row.reduce((a, b) => a + b, 0);
    t.append(h("tr", {}, h("th", { class: "rowh" }, CLS_L[r].split(" ")[0], h("span", { class: "dim" }, ` (${rs})`)),
      row.map((v, j) => {
        const share = rs ? v / rs : 0;
        return h("td", { class: m.cols[j] === r ? "diag" : "", title: `hand ${CLS_L[r]} → predicted ${m.cols[j] === "none" ? "not determined" : CLS_L[m.cols[j]]}: ${v} of ${rs} (${rs ? (100 * share).toFixed(0) : 0} %)`,
          style: { background: v ? `rgba(51,140,237,${0.12 + 0.7 * share})` : "var(--bg-2)", color: v ? "var(--text)" : "var(--dim)" } }, v);
      })));
  });
  return h("div", { class: "cm-block" }, h("div", { class: "hd" }, h("b", {}, title), h("span", { class: "acc" }, pct(m.accuracy)), h("span", { class: "sub" }, `n = ${total}`)),
    t, note ? h("div", { class: "sub" }, note) : null);
}
async function loadEval() {
  const box = $("#camEval");
  let e;
  try { e = await api("/api/camera/eval"); S.loaded.eval = true; } catch (err) { box.innerHTML = ""; box.append(emptyState("Could not load eval", err.message)); return; }
  box.innerHTML = "";
  const cm = e.cosmos && e.cosmos.confusion;
  if (e.available && cm) {
    const srcs = e.cosmos.sources;
    box.append(cmTable(cm, "Cosmos 3 Reasoner", "From cache/gin/eval.json" + (e.generated_at ? ` · ${e.generated_at}` : "")));
    if (srcs && typeof srcs === "object") box.append(h("div", { class: "chips", style: { display: "flex", gap: "4px", flexWrap: "wrap", margin: "-6px 0 12px" } },
      Object.entries(srcs).map(([k, n]) => h("span", {}, srcBadge({ source: k, is_model: k === "cosmos3-local" || k === "nim" }), ` ${n}`))));
    if (srcs && Object.keys(srcs).some((k) => k === "heuristic-fallback" || k === "placeholder"))
      box.append(h("div", { class: "note warn" }, h("b", {}, "Not all Cosmos 3: "), "some labels in this eval come from the heuristic fallback, so the matrix is not a pure Cosmos 3 result."));
    if (e.usda && e.usda.confusion) box.append(cmTable(e.usda.confusion, "USDA authors' model, same frames", "From cache/gin/eval.json"));
  } else {
    box.append(emptyState("No Cosmos 3 evaluation yet", e.reason || "cache/gin/eval.json is missing."));
    if (e.cosmos_live && e.cosmos_live.n) {
      box.append(h("div", { style: { height: "12px" } }));
      box.append(cmTable(e.cosmos_live, "Cached labels on loaded frames", `Sources: ${Object.entries(e.cosmos_live_sources || {}).map(([k, n]) => `${n} ${k}`).join(", ")}`));
    }
  }
  const u = e.usda_all_frames;
  box.append(h("h3", {}, "Baseline · the USDA authors' own model"));
  if (u && u.n) {
    box.append(cmTable(u, "PRED_CLASS vs hand label", `All ${u.n} loaded frames (computed from frames.parquet). ND = the model gave no class.`));
    const missing = CLS.filter((c) => !u.per_class[c].n);
    if (missing.length) box.append(h("div", { class: "note" }, `No loaded frame is hand-labelled ${missing.map((c) => CLS_L[c]).join(" / ")}, so those rows are empty — the matrix covers only what is loaded.`));
  } else box.append(emptyState("No frames loaded", "The baseline matrix needs hand-labelled camera frames."));
}

/* ===================================================================== videos */
async function loadVideos(force = false) {
  if (!S.vids.data || force) {
    try { S.vids.data = await api("/api/videos"); } catch (e) { $("#vidDetail").innerHTML = ""; $("#vidDetail").append(emptyState("Could not load videos", e.message)); return; }
  }
  const d = S.vids.data;
  if (!S.vids.sel || !d.videos.some((v) => v.sequence_name === S.vids.sel)) S.vids.sel = d.videos[0] ? d.videos[0].sequence_name : null;
  $("#vidCount").textContent = `${d.videos.length} loaded · ${d.missing.length} not downloaded`;
  const list = $("#vidList");
  list.innerHTML = "";
  if (!d.videos.length) list.append(h("div", { class: "dim", style: { padding: "8px" } }, "No video records yet."));
  for (const v of d.videos) {
    list.append(h("button", { class: `vitem ${v.sequence_name === S.vids.sel ? "on" : ""}`, onclick: () => { S.vids.sel = v.sequence_name; loadVideos(); } },
      h("span", { class: "th", style: v.poster_url ? { backgroundImage: `url("${v.poster_url}")` } : {} }, v.poster_url ? "" : "no poster"),
      h("span", {}, h("div", { class: "t" }, v.title || v.sequence_name),
        h("div", { class: "s" }, h("span", { class: "badge accent" }, v.year || "?"), licBadge(v.source),
          v.clips.length ? h("span", { class: "badge neutral" }, plural(v.clips.length, "clip")) : null))));
  }
  if (d.missing.length) {
    list.append(h("div", { class: "list-h" }, "Not downloaded yet"));
    for (const m of d.missing) list.append(h("div", { class: "vitem missing", title: m.scene },
      h("span", { class: "th" }, "—"), h("span", {}, h("div", { class: "t" }, m.sequence_name), h("div", { class: "s" }, h("span", { class: "badge accent" }, m.year || "?"), licBadge(m.source)))));
  }
  renderVideoDetail();
}
function renderVideoDetail() {
  const box = $("#vidDetail");
  box.innerHTML = "";
  const d = S.vids.data;
  const v = d.videos.find((x) => x.sequence_name === S.vids.sel);
  if (!v) {
    box.append(emptyState("No video records loaded", "gin.fetch downloads the 1919 USDA film, the NRCS harvest clips and the 1948 film; gin.mosaico ingest turns them into VID_* records."));
  } else {
    box.append(h("div", { class: "vd-head" }, h("h2", {}, v.title || v.sequence_name), h("span", { class: "badge accent" }, v.year),
      licBadge(v.source), h("span", { class: "badge neutral" }, v.color ? "colour" : "black & white"),
      v.duration_s ? h("span", { class: "badge neutral" }, v.duration_s < 120 ? `${fmt(v.duration_s, 0)} s` : `${fmt(v.duration_s / 60, 1)} min`) : null, h("code", {}, v.sequence_name)));
    if (v.fixture_note) box.append(h("div", { class: "note" }, h("b", {}, "Fixture: "), v.fixture_note));
    const left = h("div", {},
      h("div", { class: "player" }, v.video_url ? h("video", { src: v.video_url, poster: v.poster_url || null, controls: true, preload: "metadata", playsinline: true })
        : h("div", { class: "nov" }, "video.mp4 missing for this record")),
      h("h3", {}, "What the source says it shows"), h("div", { class: "muted" }, v.scene || "No description in the record."),
      h("div", { class: "sub", style: { marginTop: "6px" } }, v.source.attribution));
    const right = h("div", {});
    right.append(h("h3", { style: { marginTop: "0" } }, `Cosmos Curator clips (${v.clips.length})`));
    if (v.clips.length && v.clips.every((c) => /template/i.test(c.caption_model || ""))) right.append(h("div", { class: "note warn" },
      "These captions are templates built from the record's facts (lite curation), not Curator VLM captions."));
    if (!v.clips.length) right.append(emptyState("Not curated yet", "No rows for this video in curated/manifest.jsonl."));
    for (const c of v.clips) right.append(h("div", { class: "clip seekable", title: "Click to play this clip in the player",
      onclick: (e) => { if (e.target.tagName === "A") return; const vid = $("#vidDetail video"); if (vid && c.t0_s != null) { vid.currentTime = c.t0_s; vid.play().catch(() => {}); } } },
      h("div", { class: "h" }, h("span", {}, `${fmt(c.t0_s, 1)}–${fmt(c.t1_s, 1)} s`), c.kept ? h("span", { class: "badge ok" }, "kept") : h("span", { class: "badge warn" }, `rejected${c.reject_reason ? ": " + c.reject_reason : ""}`),
        capBadge(c.caption_model), c.url ? h("a", { href: c.url, target: "_blank" }, "clip") : null),
      h("p", {}, c.caption || h("span", { class: "dim" }, "no caption"))));
    right.append(h("h3", {}, `Cosmos 3 description (${v.descriptions.length})`));
    if (!v.descriptions.length) right.append(emptyState("No Cosmos 3 description yet", "gin.cosmos warm has not described this video's clips."));
    for (const r of v.descriptions) right.append(h("div", { class: "clip" },
      h("div", { class: "h" }, srcBadge(r), r.t0_s != null ? h("span", {}, `${fmt(r.t0_s, 1)}–${fmt(r.t1_s, 1)} s`) : null,
        r.latency_s != null ? h("span", { class: "dim" }, `latency ${r.latency_s} s`) : null),
      r.step ? h("p", {}, h("b", {}, "Step: "), String(r.step)) : null,
      h("p", {}, r.text || h("span", { class: "dim" }, r.is_model ? "(no text)" : `No model output${r.error ? ": " + r.error : ""}.`)),
      r.equipment ? h("p", { class: "muted" }, "Equipment: ", Array.isArray(r.equipment) ? r.equipment.join(", ") : String(r.equipment)) : null,
      r.safety ? h("p", { class: "muted" }, "Safety: ", Array.isArray(r.safety) ? r.safety.join("; ") : String(r.safety)) : null));
    box.append(h("div", { class: "vd-grid" }, left, right));
  }
  box.append(h("h3", { style: { marginTop: "22px" } }, `Cosmos 3 what-ifs (${d.what_ifs.length})`));
  if (!d.what_ifs.length) box.append(emptyState("No what-if generated yet", "Cosmos 3 Generator what-ifs (e.g. module wrap tearing into the cotton) appear here next to the real frame they start from, once gin.cosmos warm has rendered them."));
  for (const w of d.what_ifs) box.append(whatIfCard(w));
}
function whatIfCard(w) {
  const isImg = w.media_type && ["png", "jpg", "jpeg"].includes(w.media_type);
  return h("div", { class: `whatif ${w.placeholder ? "ph" : ""}` },
    h("div", { class: "wh" }, srcBadge(w), h("b", {}, w.change || w.title || "what-if"), w.record ? h("code", {}, w.record.sequence_name) : null,
      w.latency_s != null ? h("span", { class: "dim" }, `${w.latency_s} s`) : null),
    h("figure", {}, w.source_frame_url ? h("img", { src: w.source_frame_url, alt: "real source frame" }) : h("div", { class: "empty-state" }, "source frame not recorded"),
      h("figcaption", {}, "Real source frame")),
    h("figure", {}, w.media_url ? (isImg ? h("img", { src: w.media_url, alt: "generated" }) : h("video", { src: w.media_url, controls: true, muted: true, loop: true, preload: "metadata" }))
      : h("div", { class: "empty-state" }, "no media"),
      h("figcaption", {}, w.placeholder ? "Placeholder — not a model result" : `Generated · ${w.label}`)),
    w.prompt ? h("div", { class: "sub", style: { gridColumn: "1 / -1" } }, "Prompt: ", w.prompt.slice(0, 400)) : null);
}

/* ===================================================================== trials */
const LINT_METRIC_BTNS = [["uniformity", "Uniformity"], ["neps", "Neps"], ["length_in", "Length"]];
function initTrialControls() {
  const seg = $("#lintMetric");
  seg.innerHTML = "";
  for (const [k, l] of LINT_METRIC_BTNS) seg.append(h("button", { "data-v": k, class: S.lint.metric === k ? "on" : "", onclick: () => { S.lint.metric = k; loadLint(); } }, l));
  $$("#lintBy button").forEach((b) => b.addEventListener("click", () => { S.lint.by = b.dataset.v; loadLint(); }));
  $$("#plasticBy button").forEach((b) => b.addEventListener("click", () => { S.plastic.by = b.dataset.v; loadPlastic(); }));
  $("#plasticType").addEventListener("change", (e) => { S.plastic.type = e.target.value; loadPlastic(); });
}
function loadTrials() { loadLint(); loadPlastic(); }

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1;
  const step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
  const a = Math.floor(lo / step) * step, b = Math.ceil(hi / step) * step;
  const out = [];
  for (let v = a; v <= b + step / 2; v += step) out.push(+v.toFixed(6));
  return out;
}
async function loadLint() {
  const L = S.lint;
  $$("#lintMetric button").forEach((b) => b.classList.toggle("on", b.dataset.v === L.metric));
  $$("#lintBy button").forEach((b) => b.classList.toggle("on", b.dataset.v === L.by));
  const before = { uniformity: "uniformity_before", neps: "neps_before" }[L.metric];
  const q = new URLSearchParams({ by: L.by });
  q.append("metric", L.metric);
  if (before) q.append("metric", before);
  const box = $("#lintBody");
  let r;
  try { r = await api(`/api/trials/lint?${q}`); } catch (e) { box.innerHTML = ""; box.append(emptyState("Could not load lint lots", e.message)); return; }
  box.innerHTML = "";
  $("#lintSub").textContent = `${r.n_lots} lots · ${r.source.short} · ${r.source.license}`;
  if (!r.n_lots) { box.append(emptyState("No lint-cleaner lots loaded", "generated/ has no LOT_* records yet.")); return; }
  const info = r.metrics[L.metric];
  const unit = info.unit ? ` (${info.unit})` : "";
  box.append(h("div", { class: "legend" }, h("span", {}, h("i", { style: { background: "var(--c1)" } }), "one test lot"),
    h("span", {}, h("i", { class: "bar", style: { background: "var(--lint)" } }), "group mean ± 1 sd"),
    h("span", { class: "dim" }, `${info.label}${unit} · ${info.better ? info.better + " is better" : ""}`)));
  box.append(lintChart(r.groups, L.metric, info, box.clientWidth - 4));
  // table
  const t = h("table", { class: "grid" }, h("tr", {}, h("th", {}, L.by === "setup" ? "Setup" : L.by), h("th", { class: "num" }, "n"),
    h("th", { class: "num" }, `mean ± sd${unit}`), h("th", { class: "num" }, "min–max"), before ? h("th", { class: "num", title: "same metric measured before lint cleaning" }, "before LC (n)") : null));
  for (const g of r.groups) {
    const s = g.metrics[L.metric], b = before ? g.metrics[before] : null;
    const d = L.metric === "neps" ? 0 : L.metric === "length_in" ? 3 : 1;
    t.append(h("tr", {}, h("td", {}, h("b", {}, g.label), g.setup ? h("div", { class: "setup-txt" }, g.setup) : null),
      h("td", { class: "num" }, s.n), h("td", { class: "num" }, s.mean == null ? "—" : `${fmt(s.mean, d)} ± ${fmt(s.sd, d === 0 ? 0 : d)}`),
      h("td", { class: "num" }, s.n ? `${fmt(s.min, d)}–${fmt(s.max, d)}` : "—"),
      before ? h("td", { class: "num" }, b && b.n ? `${fmt(b.mean, d)} (${b.n})` : h("span", { class: "dim", title: "not measured for this group" }, "—")) : null));
  }
  box.append(t, h("div", { class: "note" }, r.note));
}
function lintChart(groups, metric, info, width) {
  const W = Math.max(420, width || 600), H = 250, m = { l: 46, r: 10, t: 10, b: 44 };
  const vals = groups.flatMap((g) => g.metrics[metric].values);
  if (!vals.length) return emptyState("No values", "The loaded lots have no values for this metric.");
  const ticks = niceTicks(Math.min(...vals), Math.max(...vals));
  const lo = ticks[0], hi = ticks[ticks.length - 1];
  const y = (v) => m.t + (H - m.t - m.b) * (1 - (v - lo) / (hi - lo || 1));
  const bw = (W - m.l - m.r) / groups.length;
  const svg = h("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": `${info.label} by group` });
  const d = metric === "neps" ? 0 : metric === "length_in" ? 3 : 1;
  for (const t of ticks) svg.append(h("g", { class: "tick" }, h("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }),
    h("text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end", class: "axis-l" }, metric === "length_in" ? t.toFixed(2) : t)));
  groups.forEach((g, i) => {
    const s = g.metrics[metric], cx = m.l + bw * (i + 0.5);
    const gg = h("g", {});
    if (s.sd != null) gg.append(h("line", { class: "sd", x1: cx, x2: cx, y1: y(s.mean - s.sd), y2: y(s.mean + s.sd) }));
    s.values.forEach((v, j) => {
      const jx = cx + ((j % 6) - 2.5) * Math.min(7, bw / 9) + (j % 2 ? 1.5 : -1.5);
      gg.append(h("circle", { class: "dot", cx: jx, cy: y(v), r: 4.5 }, h("title", {}, `${g.label}: ${fmt(v, d)} ${info.unit}`)));
    });
    if (s.mean != null) gg.append(h("line", { class: "mean", x1: cx - Math.min(26, bw * .35), x2: cx + Math.min(26, bw * .35), y1: y(s.mean), y2: y(s.mean) },
      h("title", {}, `${g.label} mean ${fmt(s.mean, d)} ± ${fmt(s.sd, d)} (n=${s.n})`)));
    gg.append(h("text", { x: cx, y: H - m.b + 16, "text-anchor": "middle", class: "grp" }, g.label.length > 12 ? g.label.slice(0, 11) + "…" : g.label));
    gg.append(h("text", { x: cx, y: H - m.b + 30, "text-anchor": "middle", class: "nlab" }, `n=${s.n}`));
    svg.append(gg);
  });
  return svg;
}

async function loadPlastic() {
  const P = S.plastic;
  $$("#plasticBy button").forEach((b) => b.classList.toggle("on", b.dataset.v === P.by));
  const q = new URLSearchParams();
  q.append("by", P.by); q.append("by", "size");
  if (P.type) q.set("plastic", P.type);
  const box = $("#plasticBody");
  let r;
  try { r = await api(`/api/trials/plastic?${q}`); } catch (e) { box.innerHTML = ""; box.append(emptyState("Could not load plastic runs", e.message)); return; }
  const sel = $("#plasticType");
  if (sel.options.length <= 1) for (const p of r.plastics) sel.append(h("option", { value: p }, p));
  sel.value = P.type;
  box.innerHTML = "";
  $("#plasticSub").textContent = `${r.n_runs} of ${r.n_runs_total} runs · ${r.source.short} · ${r.source.license}`;
  if (!r.n_runs_total) { box.append(emptyState("No plastic-removal runs loaded", "generated/ has no PLASTIC_RUN_* records yet.")); return; }
  const rowsK = [...new Set(r.groups.map((g) => g.key[P.by]))], sizes = r.sizes.filter((s) => r.groups.some((g) => g.key.size === s));
  box.append(h("div", { class: "legend" }, h("span", { class: "dim" }, `Cells: mean % of plastic pieces removed, n runs below. Stronger blue = more removed. ${P.type || "All plastic types"}.`)));
  const t = h("table", { class: "heat" }, h("tr", {}, h("th", { class: "rowh" }, P.by === "machine" ? "Machine" : "Machine · airflow"), sizes.map((s) => h("th", {}, s)), h("th", {}, "all sizes")));
  for (const k of rowsK) {
    const gs = r.groups.filter((g) => g.key[P.by] === k);
    const all = gs.flatMap((g) => g.pct_removed.values);
    const cell = (s) => {
      if (!s || !s.n) return h("td", { class: "cell dim" }, "—");
      const a = Math.max(0, Math.min(1, s.mean / 100));
      return h("td", { class: "cell", title: `${k}: mean ${fmt(s.mean, 1)} % (sd ${fmt(s.sd, 1)}, min ${fmt(s.min, 0)}, max ${fmt(s.max, 0)}), n=${s.n} runs`,
        style: { background: `rgba(51,140,237,${0.08 + 0.75 * a})` } }, `${fmt(s.mean, 1)} %`, h("span", { class: "n" }, `n=${s.n}`));
    };
    const mean = all.length ? all.reduce((x, y) => x + y, 0) / all.length : null;
    t.append(h("tr", {}, h("th", { class: "rowh" }, k), sizes.map((s) => cell((gs.find((g) => g.key.size === s) || {}).pct_removed)),
      cell(all.length ? { n: all.length, mean, sd: null, min: Math.min(...all), max: Math.max(...all) } : null)));
  }
  box.append(t);
  box.append(h("div", { class: "sub", style: { margin: "6px 0 0" } }, r.machines.map(([m, n]) => `${m} = ${n}`).join(" · ")));
  // loss caveat
  const L = r.loss;
  box.append(h("h3", {}, "Seed cotton lost with the plastic"));
  box.append(h("div", { class: "note warn" }, h("b", {}, `Measured in only ${L.measured} of ${L.total} runs. `), L.text));
  if (L.by_treatment.length) {
    const lt = h("table", { class: "grid" }, h("tr", {}, h("th", {}, "Treatment"), h("th", { class: "num" }, "n"), h("th", { class: "num" }, "lb/bale mean"), h("th", { class: "num" }, "min–max")));
    for (const x of L.by_treatment) lt.append(h("tr", {}, h("td", {}, x.treatment), h("td", { class: "num" }, x.n), h("td", { class: "num" }, fmt(x.mean, 2)), h("td", { class: "num" }, `${fmt(x.min, 2)}–${fmt(x.max, 2)}`)));
    box.append(lt, h("div", { class: "sub", style: { marginTop: "4px" } }, `Conditions covered: ${L.conditions.join(", ") || "—"}.`));
  }
}

/* ===================================================================== chat */
function botMsg() {
  const m = h("div", { class: "msg bot" }, h("div", { class: "who" }, h("span", { class: "av" }), "Gin Copilot"));
  $("#messages").append(m);
  return m;
}
function scrollChat() { const m = $("#messages"); m.scrollTop = m.scrollHeight; }
function welcome() {
  const m = botMsg();
  m.append(h("div", { class: "md", html: md("**Gin Copilot** on real public cotton data: USDA-ARS gin-camera frames, lint-cleaner and plastic-removal " +
    "trials, and ginning films. I answer from the records in **Mosaico**, the **Cosmos Curator** manifest and the **Cosmos 3** cache, " +
    "always with the *n* behind a number and the source of every Cosmos result. When the data has no answer, I say so.\n\n" +
    "Start with the numbered demo prompts →") }));
}
async function loadSuggestions() {
  try { const r = await api("/api/suggestions"); S.demo = r.demo; } catch { S.demo = []; }
  renderSuggestions();
}
function renderSuggestions() {
  const row = $("#suggest");
  row.innerHTML = "";
  if (!S.demo.length) row.append(h("div", { class: "dim", style: { padding: "8px" } }, "No data loaded, so no demo prompts."));
  const next = S.demo.findIndex((_, i) => !S.demoDone.has(i));
  S.demo.forEach((d, i) => row.append(h("button", { class: `sugg ${i === next ? "next" : ""} ${S.demoDone.has(i) ? "done" : ""}`,
    onclick: () => { S.demoDone.add(i); showTab("chat"); sendChat(d.label); } },
    h("span", { class: "n" }, `${i + 1}`), h("span", { class: "t" }, d.label), h("span", { class: "h" }, d.hint))));
}
$("#composer").addEventListener("submit", (e) => { e.preventDefault(); const t = $("#chatInput").value.trim(); if (t) { $("#chatInput").value = ""; sendChat(t); } });
$("#chatInput").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); } });
$("#chatReset").onclick = async () => {
  if (S.sessionId) await api("/api/chat/reset", { method: "POST", body: { session_id: S.sessionId } }).catch(() => {});
  S.sessionId = null; S.demoDone.clear(); $("#messages").innerHTML = ""; welcome(); renderSuggestions();
};
async function sendChat(text) {
  if (S.busy) return;
  S.busy = true;
  const idx = S.demo.findIndex((d) => d.label === text);
  if (idx >= 0) S.demoDone.add(idx);
  renderSuggestions();
  $("#messages").append(h("div", { class: "msg user" }, h("span", { class: "bubble" }, text)));
  const m = botMsg();
  const st = { m, textEl: null, buf: "", tools: {}, thinkEl: null, thinkBuf: "" };
  const caret = h("div", { class: "caret md" });
  m.append(caret);
  scrollChat();
  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: text, session_id: S.sessionId }) });
    if (!r.ok) throw new Error(await r.text());
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let k;
      while ((k = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, k); buf = buf.slice(k + 2);
        const data = block.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).replace(/^ /, "")).join("\n");
        if (!data) continue;
        let ev; try { ev = JSON.parse(data); } catch { continue; }
        caret.remove(); handleEvent(st, ev); m.append(caret); scrollChat();
      }
    }
  } catch (e) {
    m.append(h("div", { class: "toolcall err" }, "⚠ ", String(e.message || e)));
  } finally { caret.remove(); S.busy = false; scrollChat(); }
}
function handleEvent(st, ev) {
  const m = st.m;
  if (ev.session_id) { S.sessionId = ev.session_id; return; }
  switch (ev.type) {
    case "text":
      if (!st.textEl) { st.textEl = h("div", { class: "md" }); m.append(st.textEl); }
      st.buf += ev.delta; st.textEl.innerHTML = md(st.buf); break;
    case "thinking":
      if (!st.thinkEl) { st.thinkEl = h("details", { class: "thinking" }, h("summary", {}, "Thinking…"), h("div", {})); m.append(st.thinkEl); }
      st.thinkBuf += ev.delta; st.thinkEl.lastChild.textContent = st.thinkBuf; break;
    case "tool_start": {
      st.textEl = null; st.buf = "";
      const args = Object.entries(ev.input || {}).map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`).join(" ");
      const row = h("div", { class: "toolcall" }, h("span", { class: "spin" }), h("span", { class: "tn" }, ev.name), h("span", { class: "ta" }, args), h("span", { class: "ts" }, "running"));
      st.tools[ev.id] = row; m.append(row); break;
    }
    case "tool_end": {
      const row = st.tools[ev.id];
      if (row) { row.firstChild.replaceWith(h("span", { class: ev.ok ? "ok" : "" }, ev.ok ? "✓" : "✕")); row.classList.toggle("err", !ev.ok); row.lastChild.textContent = ev.summary || ""; }
      break;
    }
    case "card": st.textEl = null; st.buf = ""; m.append(renderCard(ev.card)); break;
    case "ui": m.append(uiJump(ev)); break;
    case "error": m.append(h("div", { class: "toolcall err" }, "⚠ ", ev.message)); break;
    case "done": if (st.thinkEl) st.thinkEl.firstChild.textContent = "Reasoning"; break;
  }
}
const TAB_L = { flow: "How it works", camera: "Gin camera", videos: "Videos", trials: "Gin trials" };
function applyUi(a) {
  if (a.tab === "camera") Object.assign(S.cam, { cls: a.cls || "", day: a.day || "", label: "hand", disagree: false, limit: 120 });
  if (a.tab === "videos" && a.sequence) S.vids.sel = a.sequence;
}
function uiJump(a) {
  applyUi(a);
  const what = [a.cls && CLS_L[a.cls], a.day, a.sequence, a.trial && `${a.trial} trials`].filter(Boolean).join(" · ");
  return h("div", { class: "jump" }, h("button", { class: "btn small", onclick: () => { applyUi(a); showTab(a.tab); } }, `Open ${TAB_L[a.tab] || a.tab}${what ? " · " + what : ""} →`));
}
function renderCard(c) {
  if (c.type === "frames") return h("div", { class: "card frames" }, h("div", { class: "ct" }, c.title),
    h("div", { class: "thumbs" }, c.frames.map((f) => h("figure", {}, h("img", { src: f.url, loading: "lazy", onclick: () => lightbox(f), alt: f.id }),
      h("figcaption", {}, clsEl(f.hand), f.usda && f.usda !== f.hand ? h("span", { class: "dim" }, ` USDA: ${CLS_L[f.usda]}`) : null, f.cosmos ? srcBadge(f.cosmos) : null)))),
    c.total > c.frames.length ? h("div", { class: "cn" }, `${c.frames.length} of ${c.total} shown`) : null);
  if (c.type === "table") {
    const t = h("table", { class: "grid" }, h("tr", {}, c.columns.map((col) => h("th", {}, col.l))));
    for (const r of c.rows) t.append(h("tr", {}, c.columns.map((col) => h("td", { class: typeof r[col.k] === "number" ? "num" : "" }, r[col.k] ?? "—"))));
    if (c.rows.length > 6) return h("details", { class: "card" }, h("summary", { class: "ct" }, `${c.title} · table (${c.rows.length} rows)`),
      h("div", { class: "tbl" }, t), c.note ? h("div", { class: "cn" }, c.note) : null);
    return h("div", { class: "card" }, h("div", { class: "ct" }, c.title), h("div", { class: "tbl" }, t), c.note ? h("div", { class: "cn" }, c.note) : null);
  }
  if (c.type === "matrix") return h("div", { class: "card" }, cmTable(c, c.title, c.note));
  if (c.type === "note") return h("div", { class: `note ${c.level || ""}` }, c.text);
  if (c.type === "video") return h("div", { class: "card video" }, h("div", { class: "ct" }, c.title, " ", h("span", { class: "badge accent" }, c.year), " ", licBadge({ license: c.license, internal_only: c.internal_only })),
    c.video_url ? h("video", { src: c.video_url, poster: c.poster_url || null, controls: true, preload: "metadata" }) : h("div", { class: "dim" }, "no playable video"),
    c.scene ? h("div", { class: "cn" }, c.scene) : null);
  return h("pre", {}, JSON.stringify(c, null, 2));
}

/* ===================================================================== credits */
async function openCredits() {
  $("#creditsModal").classList.remove("hidden");
  const box = $("#creditsBody");
  try { S.sources = S.sources || await api("/api/sources"); } catch (e) { box.textContent = e.message; return; }
  box.innerHTML = "";
  box.append(h("div", { class: "note" }, "All data in this demo is real and public. ", h("b", {}, "INTERNAL ONLY"),
    " sources (CC BY-NC-ND) are fine for this internal demo and must be dropped before any external or commercial use."));
  for (const s of S.sources.sources) box.append(h("div", { class: "credit" },
    h("div", { class: "t" }, s.title, licBadge(s), h("span", { class: "badge neutral" }, `${s.records} records loaded`)),
    h("div", { class: "a" }, s.authors),
    h("div", { class: "l" }, h("a", { href: s.url, target: "_blank", rel: "noopener" }, s.url), s.doi ? h("span", {}, `DOI ${s.doi}`) : null),
    h("div", { class: "att" }, s.attribution)));
  box.append(h("div", { class: "sub", style: { marginTop: "10px" } }, "Models: NVIDIA Cosmos Curator, NVIDIA Cosmos 3 (Reasoner, Generator); Mosaico for the data platform; Claude for the chat."));
}
$("#creditsBtn").onclick = openCredits;
$("#creditsClose").onclick = () => $("#creditsModal").classList.add("hidden");
$("#creditsModal").addEventListener("click", (e) => { if (e.target.id === "creditsModal") $("#creditsModal").classList.add("hidden"); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { $("#creditsModal").classList.add("hidden"); $("#lightbox").classList.add("hidden"); } });

/* ===================================================================== boot */
(async function boot() {
  initTrialControls();
  welcome();
  loadSuggestions();
  await loadHealth();
  const want = (location.hash || "").slice(1) || lsGet("gin.tab", "flow");
  showTab(want);
  setInterval(loadHealth, 30000);
  window.addEventListener("hashchange", () => { const t = location.hash.slice(1); if (t && t !== S.tab) showTab(t); });
  window.addEventListener("resize", () => { if (S.tab === "trials") loadLint(); });
})();
