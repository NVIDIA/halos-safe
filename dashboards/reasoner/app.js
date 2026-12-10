/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

"use strict";

const el = (id) => document.getElementById(id);
const video = el("video");
let catalog,
  report,
  base,
  active = -2,
  revision = 0;
let frames = [],
  markers = [],
  imageIndex = new Map();

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}
const label = (key) =>
  String(key)
    .replaceAll("_", " ")
    .replace(/^./, (c) => c.toUpperCase());
const seconds = (time) => time.toFixed(2) + " s";
async function read(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error(response.status + " " + url);
  return response.json();
}

function seek(index) {
  video.pause();
  // Reset the ended stream before selecting an earlier sample in Chromium.
  if (video.ended) video.load();
  video.currentTime = Math.max(0, frames[index].video_time_s - report.media.video_start_s);
  sync(video.currentTime);
}

function sync(time) {
  if (!frames.length) return;
  const clock = time + report.media.video_start_s;
  el("clock").textContent = seconds(clock);
  // A sparse pair remains visible until the next recorded sample, including on backward seeks.
  const index = frames.findLastIndex((frame) => frame.video_time_s <= clock + 0.000001);
  if (index === active) return;
  if (active >= 0) markers[active].removeAttribute("aria-current");
  active = index;
  for (const view of ["front", "bev"]) {
    const image = el(view);
    if (index < 0) image.removeAttribute("src");
    else image.src = base + frames[index][view];
    el(view + "-id").textContent = index < 0 ? "" : frames[index][view + "_id"];
  }
  el("sample").textContent =
    index < 0
      ? "Awaiting first sample"
      : "Sample " + frames[index].front_id.slice(1) + " · " + seconds(frames[index].video_time_s);
  if (index >= 0) markers[index].setAttribute("aria-current", "true");
}
for (const event of ["timeupdate", "seeking", "seeked", "loadedmetadata", "ended"]) {
  video.addEventListener(event, () => sync(video.currentTime));
}
if ("requestVideoFrameCallback" in video) {
  const draw = (_, frame) => {
    if (!video.paused && !video.seeking) sync(frame.mediaTime);
    video.requestVideoFrameCallback(draw);
  };
  video.requestVideoFrameCallback(draw);
}
video.addEventListener("error", () => {
  if (!video.getAttribute("src")) return;
  el("media-error").hidden = false;
  el("media-error").textContent = "The browser could not play this rollout video.";
});

function details(title, value) {
  const group = node("details", null, "field-group");
  group.append(node("summary", title));
  // Render nested assessment fields when the reviewer opens them.
  group.addEventListener("toggle", () => {
    if (group.open && group.children.length === 1) group.append(tree(value));
  });
  return group;
}
function scalar(value) {
  if (imageIndex.has(value)) {
    const button = node("button", value, "ref");
    button.onclick = () => seek(imageIndex.get(value));
    button.title = "Seek to " + value;
    return button;
  }
  return node("span", value === null ? "null" : String(value), "value");
}
function tree(value) {
  if (value === null || typeof value !== "object") return scalar(value);
  const entries = Object.entries(value);
  if (!entries.length) return node("span", Array.isArray(value) ? "[]" : "{}", "value");
  const list = node("div", null, "tree");
  for (const [key, child] of entries) {
    const name = Array.isArray(value) ? "Item " + (Number(key) + 1) : label(key);
    if (child && typeof child === "object" && Object.keys(child).length) {
      if (Array.isArray(child) && child.every((v) => imageIndex.has(v))) {
        const row = node("div", null, "row"),
          refs = node("div");
        refs.append(...child.map(scalar));
        row.append(node("span", name, "key"), refs);
        list.append(row);
      } else {
        list.append(details(name + (Array.isArray(child) ? " (" + child.length + ")" : ""), child));
      }
    } else {
      const row = node("div", null, "row");
      row.append(node("span", name, "key"), tree(child));
      list.append(row);
    }
  }
  return list;
}

function showAssessment() {
  const reasoner = report.record.extras.safety_reasoner;
  const { prediction, decisions } = reasoner;
  const summaries = report.record.summaries ?? {};
  const invalidDecision = summaries["safety_reasoner/classification_valid"] === 0;
  const invalidExplanation = summaries["safety_reasoner/explanation_valid"] === 0;
  const rows = el("decisions");
  rows.replaceChildren();
  for (const [key, name] of [
    ["at_fault_collision", "At-fault collision"],
    ["offroad", "Offroad"],
  ]) {
    const event = prediction?.events?.find((item) => item.event_type === key);
    const outcome = invalidDecision
      ? "invalid"
      : (decisions?.[key] ?? event?.occurrence ?? "unavailable");
    // The evaluator locks the first-pass verdict even if the explanation describes another label.
    const revised = reasoner.label_revision_attempts?.includes(key);
    let confidence = event?.confidence ? label(event.confidence) : "Unavailable";
    if (revised) confidence = "Unavailable (explanation disagrees)";
    if (invalidDecision || invalidExplanation) confidence = "Unavailable";
    const row = node("tr"),
      heading = node("th", name),
      result = node("td");
    heading.scope = "row";
    result.append(node("span", label(outcome), "badge " + outcome));
    row.append(heading, result, node("td", confidence));
    rows.append(row);
  }
  el("summary").textContent = prediction?.summary || "No structured summary was produced.";
  el("validity").hidden = !invalidDecision && !invalidExplanation;
  el("validity").textContent = [
    invalidDecision && "The evaluator marked this classification invalid.",
    invalidExplanation && "The evaluator marked this explanation invalid.",
  ]
    .filter(Boolean)
    .join(" ");

  const fields = el("fields");
  fields.replaceChildren();
  if (prediction) {
    for (const event of prediction.events ?? []) {
      const title =
        event.event_type === "at_fault_collision" ? "At-fault collision" : label(event.event_type);
      fields.append(details(title, event));
    }
    for (const [key, value] of Object.entries(prediction)) {
      if (key === "events" || key === "summary") continue;
      fields.append(details(label(key), value));
    }
  } else {
    fields.append(
      node(
        "p",
        reasoner.parse_error ||
          "No structured assessment is available. See Raw output for the recorded response.",
      ),
    );
  }
  // Keep incomplete generations inspectable when parsing failed.
  const raw = prediction ?? {
    decisions: reasoner.decisions,
    decision_text: reasoner.decision_text,
    explanation_text: reasoner.explanation_text,
    parse_error: reasoner.parse_error,
  };
  el("raw-json").textContent = JSON.stringify(raw, null, 2);
}

function showMedia() {
  frames = report.media.frames;
  active = -2;
  imageIndex = new Map();
  el("media-error").textContent = report.media.error || "";
  el("media-error").hidden = !report.media.error;
  el("clock").textContent = "";
  el("sample").textContent = "";
  markers = frames.map((frame, i) => {
    imageIndex.set(frame.front_id, i);
    imageIndex.set(frame.bev_id, i);
    const button = node("button", frame.front_id.slice(1));
    button.title = frame.front_id + " / " + frame.bev_id + " · " + seconds(frame.video_time_s);
    button.setAttribute("aria-label", button.title);
    button.onclick = () => seek(i);
    return button;
  });
  el("samples").replaceChildren(...markers);
  for (const view of ["front", "bev"]) {
    el(view).removeAttribute("src");
    el(view + "-id").textContent = "";
    el(view).parentElement.disabled = !frames.length;
  }
  if (frames.length) {
    video.src = base + "rollout.mp4";
    sync(0);
  }
}
async function selectCase(index) {
  const version = ++revision;
  el("cases").value = index;
  el("position").textContent = index + 1 + " of " + catalog.cases.length;
  el("prev").disabled = index === 0;
  el("next").disabled = index === catalog.cases.length - 1;
  el("review").hidden = true;
  el("status").textContent = "Loading rollout…";
  el("status").hidden = false;
  frames = [];
  video.pause();
  video.removeAttribute("src");
  video.load();
  base = "/data/" + catalog.cases[index].path + "/";
  try {
    const result = await read(base + "case.json");
    if (version !== revision) return;
    report = result;
    showMedia();
    showAssessment();
    el("status").hidden = true;
    el("review").hidden = false;
  } catch (error) {
    if (version === revision) el("status").textContent = "Could not open rollout: " + error.message;
  }
}

async function init() {
  catalog = await read("/data/review.json");
  el("run-name").textContent = catalog.name;
  for (const [index, row] of catalog.cases.entries()) {
    el("cases").add(new Option(row.title + " · " + row.rollout_id.slice(0, 8), index));
  }
  el("cases").onchange = (event) => selectCase(Number(event.target.value));
  el("prev").onclick = () => selectCase(el("cases").selectedIndex - 1);
  el("next").onclick = () => selectCase(el("cases").selectedIndex + 1);
  const tabs = Array.from(el("tabs").children);
  for (const [index, tab] of tabs.entries()) {
    tab.onclick = () => {
      for (const view of tabs) {
        const selected = view === tab;
        view.setAttribute("aria-selected", selected);
        view.tabIndex = selected ? 0 : -1;
        el(view.getAttribute("aria-controls")).hidden = !selected;
      }
    };
    tab.onkeydown = (event) => {
      const next = {
        ArrowLeft: (index + tabs.length - 1) % tabs.length,
        ArrowRight: (index + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      tabs[next].focus();
      tabs[next].click();
    };
  }
  const dialog = document.querySelector("dialog");
  for (const image of document.querySelectorAll(".image img")) {
    image.parentElement.onclick = () => {
      if (!image.getAttribute("src")) return;
      el("enlarged").src = image.src;
      el("enlarged").alt = image.alt;
      el("dialog-title").textContent = image.alt + " · " + el(image.id + "-id").textContent;
      dialog.showModal();
    };
  }
  el("close").onclick = () => dialog.close();
  await selectCase(0);
}
init().catch((error) => {
  el("status").textContent = "Could not open review: " + error.message;
});
