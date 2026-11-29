"use strict";

const el = (id) => document.getElementById(id);
const form = el("review");
const transcript = el("transcript");
const player = el("player");
const canvas = el("waveform");
const seek = el("seek");
const decisions = {
  reference_match: "Matched the mission transcript",
  hgx_replace: "HGX replaced a word using the mission transcript",
  hgx_keep: "HGX kept Whisper's wording against the mission transcript",
};
const reasons = {
  cut_start: "Cut off at the start",
  cut_end: "Cut off at the end",
  extra_start: "Unwanted audio at the start",
  extra_end: "Unwanted audio at the end",
  overlap: "Overlapping speakers",
  unclear_audio: "Too unclear to transcribe",
  wrong_clip: "No speech or wrong clip",
  other: "Other problem",
};

const audioIssue = el("audio-issue");
audioIssue.replaceChildren(...[
  ["", "Clean cut"], ["unknown", "Not assessed"], ...Object.entries(reasons)
].map(([value, text]) => new Option(text, value)));

const params = new URLSearchParams(location.search);
const selectedClip = params.get("clip");
let target = Number(params.get("target")) || null;
const skipped = new Set(JSON.parse(sessionStorage.getItem("skipped") || "[]"));
let upcoming = [];
let clip = null;
let prefill = "";
let notePrefill = "";
let issuePrefill = "";
let serverSupportsAudio = false;
let lastSaved = null;
let clipRequest;
let audioRequest;
let audioUrl;
let audioStartFrame;
let audioSamples;
let withContext = false;
let saving = false;
let sessionSaves = 0;
let navigation = 0;
let renderedAt = 0;
const MAX_SKIPPED = 200;

async function request(url, options = {}) {
  const result = await fetch(url, options);
  if (!result.ok) {
    const details = await result.json().catch(() => ({}));
    throw new Error(details.error || `Request failed (${result.status}).`);
  }
  return result;
}

function clockTime(seconds, decimals = false) {
  const sign = seconds < 0 ? "−" : "";
  const scale = decimals ? 10 : 1;
  const ticks = Math.round(Math.abs(seconds) * scale);
  const hours = Math.floor(ticks / (3600 * scale));
  const minutes = Math.floor(ticks / (60 * scale)) % 60;
  const rest = ((ticks % (60 * scale)) / scale).toFixed(decimals ? 1 : 0);
  return sign + [hours, minutes, rest].map((part, index) =>
    String(part).padStart(index === 2 && decimals ? 4 : 2, "0")).join(":");
}

function duration(seconds) {
  if (seconds < 90) return `${Math.round(seconds)} s`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 90) return `${minutes} min`;
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

const percent = (value, digits = 0) => `${(100 * value).toFixed(digits)}%`;
const words = (text) => text.toLowerCase().match(/[a-z0-9]+(?:'[a-z0-9]+)*/g) || [];
const tidy = (text) => text.split(/\s+/).filter(Boolean).join(" ");
const sameWords = (left, right) => words(left).join(" ") === words(right).join(" ");

function showMessage(target, message, isError = false) {
  const node = el(target);
  node.textContent = message;
  node.classList.toggle("error", isError);
}

function dirty() {
  return clip && (tidy(transcript.value) !== tidy(prefill) || el("note").value.trim() !== notePrefill || audioIssue.value !== issuePrefill);
}

function allowLeave() {
  return !saving && (!dirty() || window.confirm("Leave this clip without saving your edit?"));
}

function query(extra = {}) {
  const result = new URLSearchParams();
  if (target) result.set("target", target);
  for (const [key, value] of Object.entries(extra)) {
    for (const item of [].concat(value)) if (item) result.append(key, item);
  }
  return result;
}

// Progress

async function loadProgress() {
  try {
    const progress = await (await request(`/api/progress?${query()}`)).json();
    target = target || progress.default_target;
    renderProgress(progress);
    return progress;
  } catch (error) {
    showMessage("overall-detail", error.message, true);
    return null;
  }
}

function renderProgress(progress) {
  const { done, total, remaining } = progress;
  el("overall-count").textContent = `${done.toLocaleString()} of ${total.toLocaleString()} clips reviewed`;
  el("overall-percent").textContent = total ? percent(done / total) : "";
  el("overall-meter").max = Math.max(1, total);
  el("overall-meter").value = done;
  const detail = [`${duration(progress.verified_seconds)} of verified speech`];
  if (sessionSaves) detail.push(`${sessionSaves} this session`);
  if (remaining && progress.eta_seconds) {
    detail.push(`about ${duration(progress.eta_seconds)} left at ${Math.round(progress.seconds_per_clip)} s per clip`);
  } else if (remaining) {
    detail.push(`${remaining} to go`);
  }
  el("overall-detail").textContent = detail.join(" · ");

  el("mission-progress").replaceChildren(...progress.missions.map((mission) => {
    const row = document.createElement("li");
    const head = document.createElement("div");
    head.className = "mission-head";
    const name = document.createElement("a");
    name.href = "/recordings?" + new URLSearchParams({mission: mission.mission});
    name.textContent = `Apollo ${mission.mission}`;
    const count = document.createElement("span");
    count.textContent = mission.target ? `${mission.done} / ${mission.target}`
      : mission.published ? "No eligible clips yet" : "Queued";
    head.append(name, count);
    const meter = document.createElement("progress");
    meter.max = Math.max(1, mission.target);
    meter.value = mission.done;
    meter.setAttribute("aria-label", `Apollo ${mission.mission} verified`);
    const info = document.createElement("span");
    info.className = "muted small";
    const parts = [`${mission.corrected} wording edits`, `${mission.audio_flagged ?? mission.unusable} audio problems`];
    if (mission.revisit) parts.push(`${mission.revisit} old notes to finish`);
    info.textContent = parts.join(" · ");
    info.title = `Sampled at random from ${mission.pool.toLocaleString()} automatically labelled clips ` +
      `(${mission.pool_hours.toFixed(1)} h)`;
    row.append(head, meter, info);
    return row;
  }));

  const quality = progress.quality;
  const interval = quality.interval;
  const gate = progress.gate;
  const supported = quality.audio_flags != null;
  serverSupportsAudio = supported;
  const flags = Object.entries(quality.audio_flags || {});
  const flagged = flags.reduce((sum, [, n]) => sum + n, 0);
  const assessed = (quality.audio_clean || 0) + flagged;
  el("audio-quality-detail").textContent = !supported ? "Updating the review server. Refresh in a moment." :
    [
      assessed ? `Clip audio: ${quality.audio_clean} clean, ${flagged} flagged of ${assessed} assessed.` : "Clip audio: no assessments yet.",
      ...flags.map(([reason, n]) => `${reasons[reason] || reason}: ${n}.`),
      quality.audio_unknown ? `${quality.audio_unknown} older reviews have no separate audio assessment.` : "",
    ].filter(Boolean).join(" ");
  el("gate-line").style.left = percent(gate, 1);
  el("gate-line").title = "Target for exact wording on clean cuts";
  el("gate-label").style.left = percent(gate, 1);
  el("gate-label").textContent = `${percent(gate)} wording target`;
  el("gate-interval").hidden = !supported || !interval;
  el("gate-point").hidden = !supported || !interval;
  let verdict = "Wording: waiting for sampled clips marked clean.";
  if (supported && interval) {
    const rate = quality.exact / quality.judged;
    el("gate-interval").style.left = percent(interval[0], 1);
    el("gate-interval").style.width = percent(interval[1] - interval[0], 1);
    el("gate-point").style.left = percent(rate, 1);
    verdict = `Wording on clean cuts: ${quality.exact}/${quality.judged} exact (${percent(rate)}; 95% interval ${percent(interval[0])}-${percent(interval[1])}).`;
  }
  el("gate-verdict").textContent = verdict;
  const extra = [];
  if (quality.legacy_usable) {
    extra.push(`Older reviews without an audio assessment: ${quality.legacy_exact}/${quality.legacy_usable} exact wording. Not included in the clean-cut score.`);
  }
  if (supported && quality.machine_wer != null) {
    extra.push(`Word error rate on sampled clean cuts: automatic label ${percent(quality.machine_wer, 1)}, stock Whisper ${percent(quality.whisper_wer, 1)}. Standalone hesitations are ignored.`);
  }
  if (quality.handpicked) extra.push(`${quality.handpicked} hand-picked reviews are excluded from these estimates.`);
  el("quality-detail").textContent = extra.join(" ");

  renderRecent(progress.recent);
  return progress;
}

function renderRecent(items) {
  el("recent-items").replaceChildren(...items.map((item) => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "recent-item";
    button.dataset.id = item.id;
    button.setAttribute("aria-current", String(item.id === clip?.id));
    const head = document.createElement("span");
    head.className = "recent-head";
    const where = document.createElement("span");
    where.textContent = `A${item.mission} · ${item.reel}`;
    const tag = document.createElement("span");
    tag.className = `tag ${item.state}`;
    tag.textContent = item.state === "verified" ? (item.edited ? "Corrected" : "Confirmed")
      : item.state === "unusable" ? "Unusable" : "Needs transcript";
    head.append(where, tag);
    const text = document.createElement("span");
    text.className = "muted recent-text";
    text.textContent = item.text || "";
    button.append(head, text);
    button.addEventListener("click", () => { if (item.id !== clip?.id && allowLeave()) openClip(item.id); });
    row.append(button);
    return row;
  }));
}

// Queue

async function loadNext() {
  const token = ++navigation;
  clipRequest?.abort();
  resetAudio();
  el("clip").hidden = true;
  el("complete").hidden = true;
  el("clip-message").hidden = false;
  showMessage("clip-message", "Finding the next clip…");
  try {
    const response = await request(`/api/next?${query({ last: lastSaved, skip: [...skipped] })}`);
    const { items } = await response.json();
    if (token !== navigation) return;
    if (!items.length) {
      clip = null;
      await showComplete();
      return;
    }
    upcoming = items.slice(1);
    sampleId = items[0].id;
    await openClip(items[0].id, token);
  } catch (error) {
    if (token === navigation) showMessage("clip-message", error.message, true);
  }
}

async function showComplete() {
  const progress = await loadProgress();
  el("clip-message").hidden = true;
  el("complete").hidden = false;
  const processing = progress?.missions.some(m => m.published < m.recordings);
  el("complete-heading").textContent = skipped.size ? "Only skipped clips are left"
    : processing ? "Available sample complete" : "The answer key is ready";
  el("clear-skipped").hidden = !skipped.size;
  if (skipped.size) {
    el("complete-detail").textContent = `You skipped ${skipped.size} clip(s) this session. Review them to finish the sample.`;
  } else if (progress) {
    el("complete-detail").textContent = `${progress.done} clips checked. ` +
      (processing ? "More sample clips can appear as recordings finish." :
        "Use the download for scoring stock and fine-tuned Whisper. Keep these clips out of training.");
  }
}

el("clear-skipped").addEventListener("click", () => {
  skipped.clear();
  sessionStorage.removeItem("skipped");
  loadNext();
});

el("extend").addEventListener("click", () => {
  target = (target || 100) + 50;
  params.set("target", target);
  history.replaceState(null, "", `?${params}`);
  loadProgress();
  loadNext();
});

async function openClip(id, token = ++navigation) {
  clipRequest?.abort();
  const controller = new AbortController();
  clipRequest = controller;
  clip = null;
  resetAudio();
  el("clip").hidden = true;
  el("complete").hidden = true;
  el("clip-message").hidden = false;
  showMessage("clip-message", "Loading clip…");
  try {
    const response = await request(`/api/clip/${id}`, { signal: controller.signal });
    const selected = await response.json();
    if (controller.signal.aborted || token !== navigation) return;
    renderClip(selected);
    void playClip().then(preloadUpcoming);
  } catch (error) {
    if (!controller.signal.aborted) showMessage("clip-message", error.message, true);
  }
}

function preloadUpcoming() {
  const others = upcoming.filter((item) => item.mp3).map((item) => item.id);
  for (const id of others.slice(0, 2)) {
    const ids = others.filter((other) => other !== id);
    void request(`/api/preload/${id}?${query({ clip: ids })}`).catch(() => {});
  }
}

// Clip

function diffWords(left, right) {
  // Mark the words of `right` that are missing from a longest common subsequence with `left`.
  const a = left.split(/\s+/).filter(Boolean);
  const b = right.split(/\s+/).filter(Boolean);
  const key = (word) => words(word).join(" ");
  const table = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      table[i][j] = key(a[i]) === key(b[j]) ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
    }
  }
  const marks = [];
  let i = 0;
  let j = 0;
  while (j < b.length) {
    if (i < a.length && key(a[i]) === key(b[j])) {
      marks.push([b[j], false]);
      i++;
      j++;
    } else if (i < a.length && table[i + 1][j] >= table[i][j + 1]) {
      i++;
    } else {
      marks.push([b[j], true]);
      j++;
    }
  }
  return marks;
}

function alternative(title, text, compareTo) {
  const row = document.createElement("li");
  const label = document.createElement("span");
  label.className = "alt-label";
  label.textContent = title;
  const body = document.createElement("span");
  body.className = "alt-text";
  for (const [word, changed] of diffWords(compareTo, text)) {
    const node = changed ? document.createElement("mark") : document.createTextNode("");
    node.textContent = word;
    body.append(node, " ");
  }
  const use = document.createElement("button");
  use.type = "button";
  use.className = "link";
  use.textContent = "Use this";
  use.addEventListener("click", () => {
    transcript.value = text;
    updateSaveButton();
    transcript.focus();
  });
  row.append(label, body, use);
  return row;
}

function renderClip(selected) {
  clip = selected;
  const { hgx } = clip;
  const feedback = clip.feedback || {};
  if (selectedClip) {
    const back = document.querySelector('a[href^="/recordings"]');
    const previous = document.referrer && new URL(document.referrer);
    const recording = clip.segment_id.split("/").slice(0, 2).join("/");
    back.href = previous && previous.origin === location.origin && previous.pathname === "/recordings"
      ? previous.href : "/recordings?" + new URLSearchParams({mission: clip.mission, recording});
    back.textContent = "Back to recording";
    el("skip").hidden = true;
  }
  const machine = tidy(clip.text);
  const whisper = tidy(clip.original);
  const where = [`APOLLO ${clip.mission}`, clip.collection === "archive audio" ? "INTERNET ARCHIVE" : clip.collection.toUpperCase()];
  if (hgx.speaker) where.push(hgx.speaker.trim());
  if (hgx.get != null) where.push(`GET ${clockTime(hgx.get)}`);
  el("clip-mission").textContent = where.join(" · ");
  el("clip-title").textContent = `${clip.reel.replace(/^archive-/, "")} at ${clockTime(clip.start_frame / clip.sample_rate, true)}`;

  prefill = clip.state === "verified" ? clip.verified_text : machine;
  transcript.value = prefill;
  const badge = el("clip-badge");
  badge.hidden = !clip.state;
  if (clip.state === "verified") {
    const flag = feedback.audio_issue;
    badge.textContent = flag ? `Transcript saved; audio flagged: ${reasons[flag]}` : "Saved. Edit and save again to change it";
  }
  else if (clip.state === "unusable") badge.textContent = `Marked unusable: ${reasons[feedback.issue] || feedback.issue}`;
  else if (clip.state === "revisit") badge.textContent = "Earlier note. Turn it into a transcript";

  const options = [];
  if (whisper !== prefill) options.push(alternative("Whisper heard", whisper, prefill));
  if (machine !== prefill && machine !== whisper) options.push(alternative("Automatic label", machine, prefill));
  if (clip.state === "revisit" && feedback.note) options.push(alternative("Your earlier note", tidy(feedback.note), prefill));
  el("alternatives").replaceChildren(...options);

  const source = [decisions[clip.status] || clip.status.replaceAll("_", " ")];
  if (hgx.old && hgx.proposed) source.push(`“${hgx.old}” → “${hgx.proposed}”`);
  if (hgx.line) source.push(`transcript line ${hgx.line}`);
  el("label-source").textContent = `Prefilled from the automatic label: ${source.join(", ")}.`;
  if (hgx.source_url) {
    const link = document.createElement("a");
    link.href = hgx.source_url;
    link.textContent = "Read the journal entry";
    link.target = "_blank";
    link.rel = "noopener";
    el("label-source").append(" ", link);
  }

  el("note").value = feedback.note || "";
  audioIssue.value = feedback.audio_issue ?? (clip.state === "unusable" ? feedback.issue : clip.state ? "unknown" : "");
  issuePrefill = audioIssue.value;
  notePrefill = el("note").value.trim();
  showUnusable(clip.state === "unusable");
  updateSaveButton();
  showMessage("save-message", "");
  withContext = false;
  el("context").setAttribute("aria-pressed", "false");
  el("clip-message").hidden = true;
  el("clip").hidden = false;
  for (const button of el("recent-items").querySelectorAll(".recent-item")) {
    button.setAttribute("aria-current", String(button.dataset.id === clip.id));
  }
  renderedAt = performance.now();
  transcript.focus({ preventScroll: true });
  transcript.setSelectionRange(transcript.value.length, transcript.value.length);
  updatePlayer();
}

function updateSaveButton() {
  const edited = clip && !sameWords(transcript.value, clip.text);
  const flagged = audioIssue.value && audioIssue.value !== "unknown";
  el("save").textContent = flagged ? "Save transcript and audio flag" : edited ? "Save correction" : "Confirm";
}

function showUnusable(expanded) {
  el("unusable").hidden = !expanded;
  el("unusable-toggle").setAttribute("aria-expanded", String(expanded));
}

el("reasons").replaceChildren(...Object.entries(reasons).map(([value, text]) => {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "secondary";
  button.textContent = text;
  button.addEventListener("click", () => save("unusable", value));
  return button;
}));

audioIssue.addEventListener("change", updateSaveButton);

transcript.addEventListener("input", () => {
  updateSaveButton();
  showMessage("save-message", "");
});
transcript.addEventListener("keydown", (event) => {
  if (event.key !== "Enter") return;
  if (event.repeat || event.isComposing || performance.now() - renderedAt < 400) {
    // Ignore held keys and a second press that lands on a clip that has only just appeared.
    event.preventDefault();
    return;
  }
  if (event.shiftKey) {
    event.preventDefault();
    el("skip").click();
  } else {
    event.preventDefault();
    form.requestSubmit();
  }
});
el("note").addEventListener("keydown", (event) => {
  // Enter in the note must never confirm the transcript.
  if (event.key === "Enter") event.preventDefault();
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (event.submitter && event.submitter !== el("save")) return;
  if (!event.submitter && document.activeElement !== transcript) return;
  save("verified");
});
el("unusable-toggle").addEventListener("click", () => showUnusable(el("unusable").hidden));
el("skip").addEventListener("click", () => {
  if (!clip || saving || !allowLeave()) return;
  skipped.add(clip.id);
  while (skipped.size > MAX_SKIPPED) skipped.delete(skipped.values().next().value);
  sessionStorage.setItem("skipped", JSON.stringify([...skipped]));
  loadNext();
});
window.addEventListener("beforeunload", (event) => {
  if (dirty()) {
    event.preventDefault();
    event.returnValue = true;
  }
});
document.addEventListener("keydown", (event) => {
  if (event.ctrlKey && event.code === "Space") {
    event.preventDefault();
    if (player.paused) void playClip();
    else player.pause();
  } else if (event.key === "Escape" && clip) {
    event.preventDefault();
    player.currentTime = 0;
    void playClip();
  }
});

async function save(outcome, issue = "") {
  if (saving || !clip) return;
  if (outcome === "verified" && audioIssue.value && audioIssue.value !== "unknown" && !serverSupportsAudio) {
    showMessage("save-message", "The review server is updating. Wait a moment and try again.", true);
    void loadProgress();
    return;
  }
  const text = tidy(transcript.value);
  if (outcome === "verified" && !words(text).length) {
    showMessage("save-message", "Type what was said, or choose “Can't use this clip”.", true);
    return;
  }
  saving = true;
  form.inert = true;
  showMessage("save-message", "Saving…");
  try {
    const response = await request(`/api/clip/${clip.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ outcome, text, issue, audio_issue: audioIssue.value === "unknown" ? null : audioIssue.value,
        note: el("note").value, evidence: clip.evidence,
        origin: selectedClip || clip.id !== sampleId ? "library" : "sample", revision: clip.feedback?.revision || 0 }),
    });
    await response.json();
    sessionSaves += 1;
    lastSaved = clip.id;
    prefill = text;
    notePrefill = el("note").value.trim();
    issuePrefill = audioIssue.value;
    skipped.delete(clip.id);
    sessionStorage.setItem("skipped", JSON.stringify([...skipped]));
    void loadProgress();
    saving = false;
    form.inert = false;
    if (selectedClip) {
      await openClip(clip.id);
      showMessage("save-message", "Review saved.");
    } else await loadNext();
  } catch (error) {
    saving = false;
    form.inert = false;
    showMessage("save-message", error.message, true);
    transcript.focus();
  } finally {
    saving = false;
    form.inert = false;
  }
}

// Audio

function resetAudio() {
  audioRequest?.abort();
  audioRequest = null;
  player.pause();
  player.removeAttribute("src");
  player.load();
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = null;
  audioSamples = null;
  showMessage("audio-message", "");
  updatePlayer();
}

function drawWaveform() {
  const width = Math.round(canvas.clientWidth * devicePixelRatio);
  const height = Math.round(canvas.clientHeight * devicePixelRatio);
  if (!width || !height) return;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  const center = height / 2;
  ctx.fillStyle = "#354355";
  ctx.fillRect(0, center, width, 1);
  if (!audioSamples?.length || !clip) return;
  const left = (clip.start_frame - audioStartFrame) * width / audioSamples.length;
  const right = (clip.end_frame - audioStartFrame) * width / audioSamples.length;
  if (withContext) {
    ctx.fillStyle = "#233043";
    ctx.fillRect(left, 0, right - left, height);
  }
  const bar = Math.max(2, Math.round(3 * devicePixelRatio));
  for (let x = 0; x < width; x += bar) {
    const first = Math.floor(x * audioSamples.length / width);
    const end = Math.min(audioSamples.length, Math.ceil((x + bar) * audioSamples.length / width));
    let peak = 0;
    for (let i = first; i < end; i++) peak = Math.max(peak, Math.abs(audioSamples[i]));
    const half = Math.max(1, Math.sqrt(peak / 32768) * center * 0.95);
    ctx.fillStyle = (x >= left && x <= right) ? "#ffc477" : "#6f829a";
    ctx.fillRect(x, center - half, bar - 1, half * 2);
  }
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(player.currentTime * clip.sample_rate * width / audioSamples.length, 0, 2, height);
}

function updatePlayer() {
  const length = audioSamples && clip ? audioSamples.length / clip.sample_rate :
    clip ? (clip.end_frame - clip.start_frame) / clip.sample_rate : 0;
  seek.max = length || 1;
  seek.disabled = !audioSamples;
  seek.value = player.currentTime || 0;
  el("clock").textContent = `${player.currentTime.toFixed(1)} / ${length.toFixed(1)} s`;
  el("play").textContent = audioRequest ? "Loading…" : player.paused ? "Play" : "Pause";
  el("play").disabled = Boolean(audioRequest);
  drawWaveform();
}

async function playClip() {
  if (!clip || audioRequest) return;
  const selected = clip;
  const controller = audioUrl ? null : new AbortController();
  try {
    if (controller) {
      audioRequest = controller;
      showMessage("audio-message", "Reading from the archive…");
      updatePlayer();
      const extra = { clip: upcoming.map((item) => item.id) };
      if (withContext) extra.context = "1";
      const response = await request(`/api/audio/${selected.id}?${query(extra)}`, { signal: controller.signal });
      const buffer = await response.arrayBuffer();
      if (controller.signal.aborted) return;
      audioStartFrame = Number(response.headers.get("X-Audio-Start-Frame"));
      audioSamples = new Int16Array(buffer, 44);
      audioUrl = URL.createObjectURL(new Blob([buffer], { type: "audio/wav" }));
      player.src = audioUrl;
    }
    player.playbackRate = el("slow").getAttribute("aria-pressed") === "true" ? 0.75 : 1;
    showMessage("audio-message", withContext ? "The highlighted part is the clip being labelled." : "");
    await player.play();
  } catch (error) {
    if (clip !== selected || controller?.signal.aborted || error.name === "AbortError") return;
    if (error.name === "NotAllowedError") showMessage("audio-message", "Press Play to start audio.");
    else showMessage("audio-message", error.message, true);
  } finally {
    if (controller && audioRequest === controller) {
      audioRequest = null;
      updatePlayer();
    }
  }
}

el("play").addEventListener("click", () => {
  if (player.paused) void playClip();
  else player.pause();
});
el("slow").addEventListener("click", () => {
  const slow = el("slow").getAttribute("aria-pressed") !== "true";
  el("slow").setAttribute("aria-pressed", String(slow));
  player.playbackRate = slow ? 0.75 : 1;
});
el("context").addEventListener("click", () => {
  withContext = !withContext;
  el("context").setAttribute("aria-pressed", String(withContext));
  resetAudio();
  void playClip();
});
seek.addEventListener("input", () => {
  player.currentTime = Number(seek.value);
  updatePlayer();
});
for (const event of ["timeupdate", "play", "pause", "ended"]) player.addEventListener(event, updatePlayer);
new ResizeObserver(drawWaveform).observe(canvas);

let sampleId = null;
loadProgress().then(() => selectedClip ? openClip(selectedClip) : loadNext());
