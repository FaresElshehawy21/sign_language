"use strict";
// Webcam / video / image page. Every frame goes to POST /predict.
// The frame is drawn from the raw video into a canvas: the CSS mirror on the preview does NOT
// affect it, so the model never receives a flipped image (Hard Rule 5).
const $ = (id) => document.getElementById(id);
const video = $("video"), preview = $("preview"), placeholder = $("placeholder");
const grab = document.createElement("canvas");
const gctx = grab.getContext("2d");
const INTERVAL_MS = 100;   // pause after each response before the next frame
const MAX_W = 640;         // frames are scaled down to at most this width
let stream = null, objectUrl = null, previewUrl = null;
let running = false, timer = null, sourceVersion = 0;

function newSession() {
  const a = new Uint8Array(12);
  crypto.getRandomValues(a);
  return "s" + Array.from(a, (b) => b.toString(16).padStart(2, "0")).join("");
}
function setText(id, text) { const el = $(id); if (el.textContent !== text) el.textContent = text; }
function pct(x) { return x === null || x === undefined ? "–" : (x * 100).toFixed(1) + "%"; }
function showError(msg) { const e = $("error"); e.textContent = msg || ""; e.hidden = !msg; }
function showMode(mode) {
  video.hidden = mode !== "video";
  preview.hidden = mode !== "image";
  placeholder.hidden = mode !== "none";
}
function resetResult() {
  setText("letter", "–"); setText("status", "Waiting…");
  $("barfill").style.width = "0%";
  for (const id of ["raw", "conf", "top3", "hand", "votes", "srv", "rtt"]) setText(id, "–");
}

function render(r, rtt) {
  showError("");
  const windowed = !!r.stable_window;               // a session is active: use the majority vote
  const shown = windowed ? r.stable_sign : r.sign;
  setText("letter", shown || "–");
  if (r.status === "no_hand") setText("status", "No hand detected");
  else if (r.status === "uncertain") setText("status", "Not sure (confidence " + pct(r.confidence) + ")");
  else if (windowed) setText("status", r.stable_sign ? "Sign: " + r.stable_sign : "Hold steady…");
  else setText("status", "Sign: " + r.sign);
  const bar = $("barfill");
  bar.style.width = r.confidence ? (r.confidence * 100).toFixed(0) + "%" : "0%";
  bar.classList.toggle("low", r.status !== "ok");
  setText("raw", r.sign || (r.status === "uncertain" ? "(not sure)" : "–"));
  setText("conf", pct(r.confidence));
  setText("top3", r.top3.length ? r.top3.map((t) => t.sign + " " + pct(t.confidence)).join(", ") : "–");
  setText("hand", r.handedness || "–");
  setText("votes", windowed ? r.stable_votes + "/" + r.stable_window : "–");
  setText("srv", r.server_ms.toFixed(1) + " ms");
  setText("rtt", rtt.toFixed(0) + " ms");
}

function toBlob(source, sw, sh) {
  const w = Math.min(sw, MAX_W), h = Math.round((sh * w) / sw);
  grab.width = w; grab.height = h;
  gctx.drawImage(source, 0, 0, w, h);
  return new Promise((resolve) => grab.toBlob(resolve, "image/jpeg", 0.85));
}

async function postBlob(blob, session) {
  if (!blob) throw new Error("Could not encode this frame.");
  const fd = new FormData();
  fd.append("file", blob, "frame.jpg");
  if (session) fd.append("session_id", session);
  const t0 = performance.now();
  const res = await fetch("/predict", { method: "POST", body: fd });
  const rtt = performance.now() - t0;
  if (!res.ok) {
    let msg = "Server error " + res.status;
    try { const j = await res.json(); if (typeof j.detail === "string") msg = j.detail; } catch (_) {}
    throw new Error(msg);
  }
  return { result: await res.json(), rtt };
}

async function tick(version, session) {
  if (!running || version !== sourceVersion) return;
  if (video.readyState >= 2 && video.videoWidth > 0) {
    try {
      const blob = await toBlob(video, video.videoWidth, video.videoHeight);
      if (version !== sourceVersion || !running) return;
      const { result, rtt } = await postBlob(blob, session);
      if (version === sourceVersion && running) render(result, rtt);
    } catch (e) {
      if (version === sourceVersion && running) showError(e.message || "Request failed.");
    }
  }
  if (running && version === sourceVersion) timer = setTimeout(() => tick(version, session), INTERVAL_MS);
}

function beginLoop() {
  running = true;
  $("start").disabled = true; $("stop").disabled = false;
  tick(sourceVersion, newSession());
}

function stopAll() {
  sourceVersion += 1;
  running = false; clearTimeout(timer);
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  video.pause(); video.srcObject = null; video.removeAttribute("src"); video.load();
  if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
  if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; preview.removeAttribute("src"); }
  $("start").disabled = false; $("stop").disabled = true;
}

function cameraMessage(e) {
  if (!navigator.mediaDevices) return "The camera needs http://127.0.0.1:8000 or http://localhost:8000.";
  if (e && e.name === "NotAllowedError") return "Camera permission was denied. Allow it in the browser address bar and try again.";
  if (e && e.name === "NotFoundError") return "No camera was found.";
  if (e && e.name === "NotReadableError") return "The camera is in use by another app (Zoom, Teams…). Close it and try again.";
  return "Could not start the camera.";
}

$("start").addEventListener("click", async () => {
  stopAll(); resetResult(); showError("");
  const version = sourceVersion;
  try {
    if (!navigator.mediaDevices) throw new Error("no mediaDevices");
    const camera = await navigator.mediaDevices.getUserMedia(
      { video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    if (version !== sourceVersion) { camera.getTracks().forEach((t) => t.stop()); return; }
    stream = camera;
  } catch (e) { if (version === sourceVersion) showError(cameraMessage(e)); return; }
  video.classList.add("mirror");        // mirrored preview only
  video.srcObject = stream;
  showMode("video");
  try { await video.play(); } catch (_) {
    if (version === sourceVersion) { stopAll(); showMode("none"); showError("Could not play the camera preview."); }
    return;
  }
  if (version === sourceVersion) beginLoop();
});

$("stop").addEventListener("click", () => { stopAll(); showMode("none"); });

$("vidfile").addEventListener("change", async (ev) => {
  const f = ev.target.files[0]; ev.target.value = ""; if (!f) return;
  stopAll(); resetResult(); showError("");
  const version = sourceVersion;
  objectUrl = URL.createObjectURL(f);
  video.classList.remove("mirror");     // uploaded videos are shown as they are
  video.src = objectUrl;
  showMode("video");
  try { await video.play(); } catch (_) {
    if (version === sourceVersion) { stopAll(); showMode("none"); showError("This video file cannot be played in the browser."); }
    return;
  }
  if (version === sourceVersion) beginLoop();
});

video.addEventListener("ended", () => {   // a video file reached its end: stop sending frames
  if (running) { running = false; clearTimeout(timer); $("start").disabled = false; $("stop").disabled = true; }
});

$("imgfile").addEventListener("change", async (ev) => {
  const f = ev.target.files[0]; ev.target.value = ""; if (!f) return;
  stopAll(); resetResult(); showError("");
  const version = sourceVersion;
  try {
    const bmp = await createImageBitmap(f);
    if (version !== sourceVersion) { bmp.close(); return; }
    previewUrl = URL.createObjectURL(f);
    preview.src = previewUrl;
    showMode("image");
    const blob = await toBlob(bmp, bmp.width, bmp.height);
    bmp.close();
    if (version !== sourceVersion) return;
    const { result, rtt } = await postBlob(blob);
    if (version === sourceVersion) render(result, rtt);
  } catch (e) { if (version === sourceVersion) showError(e.message || "Could not read this image."); }
});

async function init() {
  showMode("none");
  try {
    const [h, v] = await Promise.all([
      fetch("/health").then((r) => r.json()), fetch("/vocabulary").then((r) => r.json())]);
    const box = $("letters");
    v.letters.forEach((l) => {
      const s = document.createElement("span"); s.className = "chip"; s.textContent = l; box.appendChild(s);
    });
    $("model").textContent = "Model: " + h.run_name + " · confidence threshold " + h.threshold +
      " · not supported: " + v.unsupported.join(", ");
  } catch (_) { showError("Cannot reach the server. Is uvicorn running?"); }
}
init();

// ---- Feedback (consent-based). Sends only letters, never an image or video. ----
(function () {
  const sel = $("fb-letter"), msg = $("fb-msg"), box = $("fb-consent"), letterEl = $("letter");
  const target = document.createElement("p");
  target.className = "note"; target.id = "fb-target"; target.textContent = "Last letter shown: –";
  msg.parentNode.insertBefore(target, msg);
  let last = null, lastAt = 0;     // the last letter the page showed, and when

  new MutationObserver(() => {
    const t = letterEl.textContent.trim();
    if (/^[A-Y]$/.test(t)) { last = t; lastAt = Date.now(); target.textContent = "Last letter shown: " + t; }
  }).observe(letterEl, { childList: true, characterData: true, subtree: true });

  fetch("/vocabulary").then((r) => r.json()).then((v) => {
    v.letters.forEach((l) => {
      const o = document.createElement("option"); o.value = l; o.textContent = l; sel.appendChild(o);
    });
  }).catch(() => {});

  function shownLetter() { return last && Date.now() - lastAt < 60000 ? last : null; }   // valid for 60 s

  async function send(isCorrect) {
    msg.textContent = "";
    const shown = shownLetter();
    if (!shown) { msg.textContent = "No letter was shown in the last minute. Hold a sign until a letter appears."; return; }
    if (!box.checked) { msg.textContent = "Tick the box first. Nothing is sent without your agreement."; return; }
    if (!isCorrect && !sel.value) { msg.textContent = "Pick the letter you actually showed, then click Wrong."; return; }
    const actual = isCorrect ? shown : sel.value;
    try {
      const res = await fetch("/feedback", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ consent: true, shown_sign: shown, is_correct: isCorrect, correct_sign: actual }),
      });
      const j = await res.json();
      msg.textContent = res.ok ? j.message : (typeof j.detail === "string" ? j.detail : "Could not save feedback.");
    } catch (_) { msg.textContent = "Could not reach the server."; }
  }
  $("fb-yes").addEventListener("click", () => send(true));
  $("fb-no").addEventListener("click", () => send(false));
})();
