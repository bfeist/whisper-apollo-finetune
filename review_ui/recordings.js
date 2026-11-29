"use strict";

const el = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
let catalog = [];
let offset = Math.max(0, Number(params.get("offset")) || 0);
let revision = 0;
let searchTimer;

function options(id, entries, selected) {
  const select = el(id);
  select.replaceChildren(...entries.map(([key, label]) => new Option(label, key)));
  if (entries.some(([key]) => key === selected)) select.value = selected;
}

async function get(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load transcripts (HTTP ${response.status}).`);
  return response.json();
}

function renderSources(preferred) {
  const mission = el("mission").value;
  const recordings = catalog.filter(r => !mission || r.mission === mission);
  const ready = recordings.filter(r => r.identity);
  options("source", [["", "All recordings"], ...recordings.map(r => [r.key,
    `${mission ? "" : "Apollo " + r.mission + " · "}${r.key.split("/")[1].replace(/^archive-/, "")} · ${r.feed === "archive audio" ? "Internet Archive" : r.feed}${r.identity ? "" : " · queued"}`])], preferred || "");
  el("coverage").textContent = `${mission ? "Apollo " + mission : "All missions"} · ${ready.length} of ${recordings.length} recordings published`;
}

async function segments() {
  const seq = ++revision;
  const source = catalog.find(r => r.key === el("source").value);
  const status = el("status").value;
  const q = el("query").value.trim();
  const state = new URLSearchParams();
  if (el("mission").value) state.set("mission", el("mission").value);
  if (source) state.set("recording", source.key);
  if (status) state.set("status", status);
  if (q) state.set("q", q);
  if (offset) state.set("offset", offset);
  history.replaceState(null, "", state.size ? `/recordings?${state}` : "/recordings");
  el("segments").replaceChildren();
  el("next").disabled = el("previous").disabled = true;
  if (source && !source.identity) {
    el("summary").textContent = "Awaiting transcript publication. Completed recordings appear here automatically.";
    return;
  }
  el("summary").textContent = "Loading transcript…";
  try {
    const data = await get(`/api/segments?${new URLSearchParams({source: source?.identity || "", mission: el("mission").value, q, status, offset})}`);
    if (seq !== revision) return;
    if (offset && offset >= data.total) {
      offset = Math.max(0, Math.floor((data.total - 1) / 50) * 50);
      return segments();
    }
    options("status", [["", "All decisions"], ...data.statuses.map(s => [s, s.replaceAll("_", " ")])], status);
    el("summary").textContent = data.total ? `Segments ${offset + 1}–${offset + data.items.length} of ${data.total.toLocaleString()}` : "No matching segments.";
    el("segments").replaceChildren(...data.items.map(item => {
      const row = document.createElement("li");
      const link = document.createElement("a");
      link.href = `/?clip=${item.id}`;
      const clock = new Date(Math.floor(item.seconds)*1000).toISOString().slice(11,19);
      link.textContent = `${clock}  ${item.text}`;
      const badge = document.createElement("small");
      badge.textContent = [!source && `Apollo ${item.mission} · ${item.reel.replace(/^archive-/, "")} · ${item.collection === "archive audio" ? "Internet Archive" : item.collection}`,
        item.status.replaceAll("_", " "), item.review_state && `listening review: ${item.review_state}`]
        .filter(Boolean).join(" · ");
      row.append(link, badge);
      return row;
    }));
    el("next").disabled = offset + data.items.length >= data.total;
    el("previous").disabled = offset === 0;
  } catch (error) {
    if (seq === revision) el("summary").textContent = error.message;
  }
}

function reset() { offset = 0; return segments(); }
function clearStatus() { options("status", [["", "All decisions"]], ""); }
el("mission").onchange = () => { renderSources(); clearStatus(); reset(); };
el("source").onchange = () => { clearStatus(); reset(); };
el("status").onchange = reset;
el("query").oninput = () => { clearTimeout(searchTimer); searchTimer = setTimeout(reset, 180); };
el("next").onclick = () => { offset += 50; segments(); };
el("previous").onclick = () => { offset = Math.max(0, offset - 50); segments(); };

async function refresh() {
  try {
    const data = await get("/api/recordings");
    const first = !catalog.length;
    if (!first && catalog.length === data.length && catalog.every((r,i) =>
      r.key === data[i].key && r.identity === data[i].identity && r.segments === data[i].segments && r.feed === data[i].feed)) return;
    const key = first ? params.get("recording") : el("source").value;
    const mission = first ? params.get("mission") : el("mission").value;
    const visible = records => records.filter(r => (!mission || mission === r.mission) && (!key || r.key === key) && r.identity);
    const prior = visible(catalog);
    catalog = data;
    const missions = [...new Set(data.map(r => r.mission))].sort((a,b) => Number(a)-Number(b));
    options("mission", [["", "All missions"], ...missions.map(m => [m, `Apollo ${m}`])], mission || "");
    renderSources(key);
    if (first) {
      el("query").value = params.get("q") || "";
      if (params.get("status")) el("status").add(new Option(params.get("status"), params.get("status"), true, true));
    }
    const current = visible(catalog);
    if (first || prior.length !== current.length || prior.some((r,i) => r.identity !== current[i].identity || r.segments !== current[i].segments)) await segments();
  } catch (error) { el("coverage").textContent = error.message; }
}
refresh();
setInterval(refresh, 30000);
