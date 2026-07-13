const form = document.querySelector("#job-form");
const statusLine = document.querySelector("#status-line");
const submitButton = document.querySelector("#submit-button");
const phaseAButton = document.querySelector("#phase-a-button");
const video = document.querySelector("#video-player");
const emptyState = document.querySelector("#empty-state");
const dragonStack = document.querySelector("#dragon-stack");
const dragonOptions = document.querySelector("#dragon-options");
const livestreamChat = document.querySelector("#livestream-chat");
const captionList = document.querySelector("#caption-list");
const debugSteps = document.querySelector("#debug-steps");

const framesGrid = document.querySelector("#frames-grid");
const analysisJson = document.querySelector("#analysis-json");
const tabCommentary = document.querySelector("#tab-commentary");
const tabTimedComments = document.querySelector("#tab-timed-comments");
const tabFrames = document.querySelector("#tab-frames");
const tabAnalysis = document.querySelector("#tab-analysis");
const timedCommentsList = document.querySelector("#timed-comments-list");
const lightbox = document.querySelector("#lightbox");
const lightboxImg = document.querySelector("#lightbox-img");

let commentary = [];
let frameReactions = [];
let activeChatId = "";
let pollTimer = null;
let syncChatTimer = null;
function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

let reactionLoopTimer = null;
let dragonProfiles = {};
let waitingForJob = false;
let currentJobId = null;
let isCancelling = false;
let approvedCaptionText = {};
let clearedChatAfterApprovals = false;
let lastQuickChatStyle = "";
let latestQuickChatMessage = null;
let quickChatReplyInFlight = false;
let consecutiveQuickChatCount = 0;
let shownValidationEventCount = 0;
let playedFrameReactionIds = new Set();
const dragonIdleTimers = new Map();
const dragonAnimationTimers = new Map();
const dragonCooldowns = new Map();
const QUICK_CHAT_INTRO_STAGGER_MS = 2800;
const QUICK_CHAT_IDLE_START_DELAY_MS = 2200;
const QUICK_CHAT_REPLY_PROBABILITY = 0.35;
const API_TIMEOUT_MS = 30000;
const SUBMIT_RETRY_DELAYS_MS = [0, 1000, 2000];
const POLL_INTERVAL_MS = 1800;
submitButton.disabled = true;

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchWithTimeout(url, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), API_TIMEOUT_MS);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error("The API did not respond within 30 seconds.");
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

async function createJobWithRetry(payload) {
  let lastError;
  for (let attempt = 0; attempt < SUBMIT_RETRY_DELAYS_MS.length; attempt += 1) {
    if (SUBMIT_RETRY_DELAYS_MS[attempt]) {
      await delay(SUBMIT_RETRY_DELAYS_MS[attempt]);
    }
    try {
      const response = await fetchWithTimeout(BASE_URL + "/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        const message = error.detail || "Could not create job.";
        if (response.status < 500) throw Object.assign(new Error(message), { retryable: false });
        throw Object.assign(new Error(message), { retryable: true });
      }
      return await response.json();
    } catch (error) {
      lastError = error;
      if (error.retryable === false) {
        throw error;
      }
    }
  }
  throw lastError || new Error("Could not create job.");
}

// Tab Switching Logic
const tabButtons = document.querySelectorAll(".tab-button");
const tabPanels = document.querySelectorAll(".tab-panel");

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const targetId = btn.getAttribute("aria-controls");

    tabButtons.forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", b === btn ? "true" : "false");
    });

    tabPanels.forEach((panel) => {
      const isActive = panel.id === targetId;
      panel.classList.toggle("active", isActive);
      panel.hidden = !isActive;
    });
  });
});

// Lightbox Modal Logic
lightbox.addEventListener("click", () => {
  lightbox.classList.remove("active");
  lightbox.setAttribute("aria-hidden", "true");
});

function showLightbox(src) {
  lightboxImg.src = src;
  lightbox.classList.add("active");
  lightbox.setAttribute("aria-hidden", "false");
}

function selectedStyles() {
  return [...form.querySelectorAll('input[name="styles"]:checked')].map((input) => input.value);
}

function dragonForStyle(style) {
  return dragonProfiles[style] || {
    name: "Dragon",
    style: style,
    image: "",
    color: "#ffcc5c",
  };
}

function profileColor(index) {
  return `hsl(${(index * 74 + 205) % 360} 78% 73%)`;
}

function renderDragonOptions(profiles) {
  dragonOptions.innerHTML = "";
  dragonProfiles = {};

  profiles.forEach((profile, index) => {
    const dragon = {
      key: profile.key,
      name: profile.character_name || profile.name,
      style: profile.name,
      image: profile.profile_image || "",
      color: profileColor(index),
      cannedResponses: profile.canned_responses || [],
      introPool: [],
      quickChatPool: splitQuickChatMessages(profile.canned_responses || []),
      animations: profile.animations || [],
    };
    dragonProfiles[dragon.key] = dragon;

    const option = document.createElement("label");
    option.className = "dragon-option";

    const input = document.createElement("input");
    input.type = "checkbox";
    input.name = "styles";
    input.value = dragon.key;
    input.checked = true;

    const image = document.createElement("img");
    image.src = dragon.image;
    image.alt = "";

    const text = document.createElement("span");
    const name = document.createElement("strong");
    name.textContent = dragon.name;
    const style = document.createElement("small");
    style.textContent = dragon.style;

    text.append(name, style);
    option.append(input, image, text);
    dragonOptions.append(option);
  });

  renderDragonStack();
}

function hydrateQuickChatPools(modalMessages = {}) {
  Object.entries(dragonProfiles).forEach(([style, dragon]) => {
    const styleMessages = modalMessages[style] || {};
    dragon.quickChatPool = [
      ...splitQuickChatMessages(dragon.cannedResponses || []),
      ...splitQuickChatMessages(styleMessages.messages || []),
    ];
    dragon.introPool = splitQuickChatMessages(styleMessages.introductions || []);
  });
}

async function loadDragonQuickChat() {
  try {
    const response = await fetch(BASE_URL + "/api/dragons/quick-chat?limit=200");
    if (!response.ok) {
      throw new Error("Could not load Modal quick-chat messages.");
    }
    hydrateQuickChatPools(await response.json());
  } catch (error) {
    console.warn(error);
    hydrateQuickChatPools({});
  }
}

async function loadDragonProfiles() {
  try {
    const response = await fetch(BASE_URL + "/api/dragons");
    if (!response.ok) {
      throw new Error("Could not load dragon profiles.");
    }
    const profiles = await response.json();
    renderDragonOptions(profiles);
    await loadDragonQuickChat();
    submitButton.disabled = false;
    phaseAButton.disabled = false;
  } catch (error) {
    setStatus(error.message);
  }
}

function setStatus(message) {
  statusLine.textContent = message;
}

function setLoading(isLoading) {
  submitButton.disabled = isLoading;
  phaseAButton.disabled = isLoading;
  submitButton.textContent = isLoading ? "... Running" : "Run commentary";
}

submitButton.addEventListener("mouseenter", () => {
  if (submitButton.disabled && !isCancelling) {
    submitButton.textContent = "x Stop Now";
  }
});
submitButton.addEventListener("mouseleave", () => {
  if (submitButton.disabled && !isCancelling) {
    submitButton.textContent = "... Running";
  }
});
submitButton.addEventListener("click", async () => {
  if (!submitButton.disabled) return;
  if (!currentJobId || isCancelling) return;
  isCancelling = true;
  submitButton.textContent = "x Stopping...";
submitButton.disabled = true;
phaseAButton.disabled = true;
  try {
    await fetch(`${BASE_URL}/api/jobs/${currentJobId}`, { method: "DELETE" });
  } catch (_) { /* ignore */ }
  waitingForJob = false;
  clearWaitingDragons();
  clearInterval(pollTimer);
  pollTimer = null;
  setStatus("Cancelled");
  isCancelling = false;
  currentJobId = null;
  setLoading(false);
});

function randomDelay() {
  return 5000 + Math.floor(Math.random() * 4000);
}

function randomItem(items) {
  return items[Math.floor(Math.random() * items.length)];
}

function splitQuickChatText(text) {
  return (text || "")
    .split(/(?<=[.!?])\s+/)
    .map((sentence) => sentence.trim())
    .filter(Boolean);
}

function splitQuickChatMessages(messages = []) {
  return messages.flatMap(splitQuickChatText);
}

function takeQuickChatMessage(style) {
  const dragon = dragonForStyle(style);
  const pool = dragon.quickChatPool || [];
  if (!pool.length) {
    return "";
  }
  const index = Math.floor(Math.random() * pool.length);
  const [message] = pool.splice(index, 1);
  return message;
}

function takeIntroMessage(style) {
  const dragon = dragonForStyle(style);
  const pool = dragon.introPool || [];
  if (!pool.length) {
    return "";
  }
  const index = Math.floor(Math.random() * pool.length);
  const [message] = pool.splice(index, 1);
  return message;
}

function resetQuickChatScheduling() {
  lastQuickChatStyle = "";
  latestQuickChatMessage = null;
  quickChatReplyInFlight = false;
  consecutiveQuickChatCount = 0;
  dragonCooldowns.clear();
}

function markQuickChatSpeaker(style, styles) {
  dragonCooldowns.forEach((waitingForStyles, cooledStyle) => {
    if (cooledStyle === style) return;
    waitingForStyles.delete(style);
    if (!waitingForStyles.size) {
      dragonCooldowns.delete(cooledStyle);
    }
  });

  if (lastQuickChatStyle === style) {
    consecutiveQuickChatCount += 1;
  } else {
    lastQuickChatStyle = style;
    consecutiveQuickChatCount = 1;
  }

  if (consecutiveQuickChatCount >= 2) {
    dragonCooldowns.set(style, new Set(styles.filter((candidate) => candidate !== style)));
    consecutiveQuickChatCount = 0;
    lastQuickChatStyle = "";
  }
}

function scheduleTimer(key, callback, delayMs) {
  const timer = setTimeout(() => {
    dragonIdleTimers.delete(key);
    callback();
  }, delayMs);
  dragonIdleTimers.set(key, timer);
}

function scheduleDragonIntroductions(styles) {
  const intros = styles
    .map((style) => ({ style, text: takeIntroMessage(style) }))
    .filter((intro) => intro.text);

  intros.forEach(({ style, text }, index) => {
    scheduleTimer(`__intro_${index}__`, () => {
      if (!waitingForJob) return;
      if (!selectedStyles().includes(style)) return;
      animateDragon(style);
      appendIdleChatMessage(style, text);
    }, index * QUICK_CHAT_INTRO_STAGGER_MS);
  });

  resetQuickChatScheduling();
  return intros.length;
}

function clearDragonAnimation(style) {
  const timer = dragonAnimationTimers.get(style);
  if (timer) {
    clearInterval(timer);
    dragonAnimationTimers.delete(style);
  }
}

function clearWaitingDragons() {
  dragonIdleTimers.forEach((timer) => clearTimeout(timer));
  dragonIdleTimers.clear();
  dragonAnimationTimers.forEach((timer) => clearInterval(timer));
  dragonAnimationTimers.clear();
  resetQuickChatScheduling();
  hideAllDragonBubbles();
}

function setPreviewVideo(src) {
  if (src && video.src !== src) {
    video.src = src;
  }
  emptyState.classList.toggle("is-hidden", Boolean(src));
}

function appendIdleChatMessage(style, text) {
  livestreamChat.append(buildChatMessage({ style, text }));
  livestreamChat.scrollTop = livestreamChat.scrollHeight;
  latestQuickChatMessage = { style, text };
  maybeRequestQuickChatReply(latestQuickChatMessage);
}

async function maybeRequestQuickChatReply(source) {
  if (!waitingForJob || quickChatReplyInFlight || !source || !source.text) return;
  const styles = selectedStyles();
  if (styles.length < 2 || !styles.includes(source.style)) return;
  if (Math.random() >= QUICK_CHAT_REPLY_PROBABILITY) return;

  const candidates = styles.filter((style) => style !== source.style);
  const replyStyle = randomItem(candidates);
  if (!replyStyle) return;

  quickChatReplyInFlight = true;
  try {
    const response = await fetchWithTimeout(BASE_URL + "/api/dragons/quick-chat/reply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source_style: source.style,
        source_text: source.text,
        reply_style: replyStyle,
      }),
    });
    if (!response.ok) return;
    if (response.status === 204) return;
    const payload = await response.json();
    if (latestQuickChatMessage !== source) return;
    if (!waitingForJob || !selectedStyles().includes(payload.style)) return;
    animateDragon(payload.style);
    livestreamChat.append(buildChatMessage({
      style: payload.style,
      text: payload.text,
      replyTo: payload.reply_to_text || source.text,
    }));
    livestreamChat.scrollTop = livestreamChat.scrollHeight;
  } catch (error) {
    // Idle replies are optional; keep the waiting chat moving if the API is unavailable.
  } finally {
    quickChatReplyInFlight = false;
  }
}

function animateDragon(style) {
  const dragon = dragonForStyle(style);
  const image = [...dragonStack.querySelectorAll(".stacked-dragon")]
    .find((item) => item.dataset.style === style);
  const frames = randomItem(dragon.animations || []);
  if (!image || !frames || !frames.length) {
    return;
  }

  clearDragonAnimation(style);
  let frameIndex = 0;
  image.src = frames[frameIndex];

  const timer = setInterval(() => {
    frameIndex += 1;
    if (frameIndex >= frames.length) {
      clearDragonAnimation(style);
      image.src = dragon.image || frames[frames.length - 1];
      return;
    }
    image.src = frames[frameIndex];
  }, 300);
  dragonAnimationTimers.set(style, timer);
}

function idleLoopTick(styles) {
  // Bail if we're no longer waiting
  if (!waitingForJob) return;

  // Pick eligible dragons (selected + has remaining quick-chat responses)
  const eligible = styles.filter((s) => {
    const d = dragonForStyle(s);
    return d.quickChatPool && d.quickChatPool.length;
  });
  if (!eligible.length) return;

  const activeEligible = eligible.filter((style) => !dragonCooldowns.has(style));
  const style = randomItem(activeEligible.length ? activeEligible : eligible);
  animateDragon(style);
  appendIdleChatMessage(style, takeQuickChatMessage(style));
  markQuickChatSpeaker(style, styles);

  const timer = setTimeout(() => idleLoopTick(styles), randomDelay());
  // Store under a fixed key so clearWaitingDragons can still cancel it
  dragonIdleTimers.set("__loop__", timer);
}

function startWaitingDragons(styles = selectedStyles()) {
  clearWaitingDragons();
  hideAllDragonBubbles();
  livestreamChat.innerHTML = "";
  livestreamChat.hidden = false;
  activeChatId = "";
  resetQuickChatScheduling();
  const introCount = scheduleDragonIntroductions(styles);
  const introDelay = introCount > 0
    ? (introCount - 1) * QUICK_CHAT_INTRO_STAGGER_MS
    : 0;

  // Kick off after a short stagger so the page feels snappy first
  scheduleTimer(
    "__loop__",
    () => idleLoopTick(styles),
    introDelay + QUICK_CHAT_IDLE_START_DELAY_MS,
  );
}

function renderCaptions(captions) {
  captionList.innerHTML = "";
  Object.entries(captions || {}).forEach(([style, text]) => {
    const dragon = dragonForStyle(style);
    const card = document.createElement("article");
    card.className = "caption-card";
    card.innerHTML = `<h3></h3><p></p>`;
    card.querySelector("h3").textContent = `${dragon.name} / ${dragon.style}`;
    card.querySelector("p").textContent = text;
    captionList.append(card);
  });
}

function renderDragonStack(styles = selectedStyles()) {
  dragonStack.innerHTML = "";
  styles.forEach((style, index) => {
    const dragon = dragonForStyle(style);
    if (!dragon.image) return;

    const wrapper = document.createElement("div");
    wrapper.className = "dragon-wrapper";
    wrapper.dataset.style = style;
    wrapper.style.setProperty("--stack-index", index);
    wrapper.style.setProperty("--dragon-color", dragon.color);

    const img = document.createElement("img");
    img.className = "stacked-dragon";
    img.src = dragon.image;
    img.alt = "";
    img.dataset.style = style;

    const bubble = document.createElement("div");
    bubble.className = "dragon-bubble";

    wrapper.append(img, bubble);
    dragonStack.append(wrapper);
  });
}

function showDragonBubble(style, text, autoHideDelayMs = 0) {
  const wrapper = [...dragonStack.querySelectorAll(".dragon-wrapper")]
    .find((el) => el.dataset.style === style);
  if (!wrapper) return;

  const bubble = wrapper.querySelector(".dragon-bubble");
  if (!bubble) return;

  if (bubble._hideTimeout) {
    clearTimeout(bubble._hideTimeout);
    bubble._hideTimeout = null;
  }

  bubble.textContent = text;
  bubble.classList.add("show");

  if (autoHideDelayMs > 0) {
    bubble._hideTimeout = setTimeout(() => {
      bubble.classList.remove("show");
      bubble._hideTimeout = null;
    }, autoHideDelayMs);
  }
}

function hideDragonBubble(style) {
  const wrapper = [...dragonStack.querySelectorAll(".dragon-wrapper")]
    .find((el) => el.dataset.style === style);
  if (!wrapper) return;

  const bubble = wrapper.querySelector(".dragon-bubble");
  if (!bubble) return;

  if (bubble._hideTimeout) {
    clearTimeout(bubble._hideTimeout);
    bubble._hideTimeout = null;
  }
  bubble.classList.remove("show");
}

function hideAllDragonBubbles() {
  dragonStack.querySelectorAll(".dragon-bubble").forEach((bubble) => {
    if (bubble._hideTimeout) {
      clearTimeout(bubble._hideTimeout);
      bubble._hideTimeout = null;
    }
    bubble.classList.remove("show");
  });
}

function showApprovedCaptions(captions) {
  Object.entries(captions || {}).forEach(([style, text]) => {
    const caption = (text || "").trim();
    if (!caption) return;

    const alreadyShown = approvedCaptionText[style] === caption;
    approvedCaptionText[style] = caption;
    showDragonBubble(style, caption, 0);
    if (!alreadyShown) {
      animateDragon(style);
    }
  });
}

function allApprovedCaptionsVisible(styles, captions) {
  return styles.length > 0 && styles.every((style) => {
    const caption = (captions[style] || "").trim();
    if (!caption) return false;

    const wrapper = [...dragonStack.querySelectorAll(".dragon-wrapper")]
      .find((el) => el.dataset.style === style);
    const bubble = wrapper ? wrapper.querySelector(".dragon-bubble") : null;
    return bubble && bubble.classList.contains("show") && bubble.textContent === caption;
  });
}

function clearRightChatAfterAllApprovals(styles, captions) {
  if (clearedChatAfterApprovals) return;
  if (!allApprovedCaptionsVisible(styles, captions)) return;
  if (shownValidationEventCount > 0) return;

  livestreamChat.innerHTML = "";
  livestreamChat.hidden = true;
  clearedChatAfterApprovals = true;
}

function renderSteps(steps) {
  debugSteps.innerHTML = "";
  (steps || []).forEach((step) => {
    const item = document.createElement("li");
    const time = step.time ? new Date(step.time).toLocaleTimeString() : "";
    item.textContent = time ? `${time} ${step.message}` : step.message;
    debugSteps.append(item);
  });
  debugSteps.scrollTop = debugSteps.scrollHeight;
}

function renderFrames(frames, observations, reactions) {
  framesGrid.innerHTML = "";
  if (!frames || !frames.length) {
    framesGrid.innerHTML = '<p class="empty-message">No frames extracted for this run.</p>';
    return;
  }

  const obsByFrameId = {};
  (observations || []).forEach((o) => { obsByFrameId[o.frame_id] = o.observation; });

  const reactionsByFrameId = {};
  (reactions || []).forEach((r) => {
    if (!reactionsByFrameId[r.frame_id]) reactionsByFrameId[r.frame_id] = [];
    reactionsByFrameId[r.frame_id].push(r);
  });

  frames.forEach((src) => {
    const filename = src.split("/").pop();
    const label = filename.split(".")[0];
    const observation = obsByFrameId[label];
    const frameReactions = reactionsByFrameId[label] || [];

    const card = document.createElement("div");
    card.className = "frame-card";
    card.role = "button";
    card.tabIndex = 0;

    let obsHtml = "";
    if (observation) {
      const subjects = (observation.subjects || []).map((s) => s.name || s).join(", ");
      const objects = (observation.objects || []).map((o) => o.name || o).join(", ");
      const actions = (observation.actions || []).map((a) => {
        if (typeof a === "string") return a;
        return [a.subject, a.action, a.target].filter(Boolean).join(" ");
      }).join("; ");
      const env = observation.environment || {};
      const setting = env.setting || "";
      const lighting = env.lighting || "";
      const place = [setting, lighting].filter(Boolean).join(", ");
      obsHtml = `<div class="frame-obs">`;
      if (subjects) obsHtml += `<span class="obs-line"><strong>Subjects:</strong> ${subjects}</span>`;
      if (objects) obsHtml += `<span class="obs-line"><strong>Objects:</strong> ${objects}</span>`;
      if (actions) obsHtml += `<span class="obs-line"><strong>Actions:</strong> ${actions}</span>`;
      if (place) obsHtml += `<span class="obs-line"><strong>Scene:</strong> ${place}</span>`;
      obsHtml += `</div>`;
    }

    let reactHtml = "";
    frameReactions.forEach((r) => {
      const dragon = dragonForStyle(r.style);
      const color = dragon.color || "var(--accent)";
      reactHtml += `<div class="frame-reaction" style="--dragon-color:${color}; border-left: 3px solid ${color}; padding-left: 8px; margin-top: 6px; font-size: 0.82rem;">`;
      reactHtml += `<strong>${dragon.name || r.style}</strong> ${escapeHtml(r.text)}`;
      reactHtml += `</div>`;
    });

    card.innerHTML = `
      <img src="${src}" alt="Frame ${label}">
      <div class="frame-info">
        <span class="frame-label">Frame ${label}</span>
        ${obsHtml}
        ${reactHtml}
      </div>
    `;

    const openHandler = () => showLightbox(src);
    card.addEventListener("click", openHandler);
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openHandler();
      }
    });

    framesGrid.appendChild(card);
  });
}

function renderAnalysis(canonical) {
  if (!canonical || !Object.keys(canonical).length) {
    analysisJson.textContent = "No analysis facts generated.";
    return;
  }
  analysisJson.textContent = JSON.stringify(canonical, null, 2);
}

function normalizeFrameReactions(events = []) {
  return events
    .filter((reaction) => Number.isFinite(Number(reaction.time)))
    .map((reaction) => ({ ...reaction, time: Number(reaction.time) }))
    .sort((left, right) => left.time - right.time);
}

function renderTimedComments(events = []) {
  timedCommentsList.innerHTML = "";
  const reactions = normalizeFrameReactions(events);
  if (!reactions.length) {
    timedCommentsList.innerHTML = '<p class="empty-message">No timed comments generated yet.</p>';
    return;
  }

  reactions.forEach((reaction) => {
    const dragon = dragonForStyle(reaction.style);
    const item = document.createElement("article");
    item.className = "timed-comment";
    item.style.setProperty("--dragon-color", dragon.color);

    const time = document.createElement("span");
    time.className = "timed-comment-time";
    time.textContent = formatFrameReactionText({ ...reaction, text: "" }).trim();

    const body = document.createElement("div");
    const meta = document.createElement("div");
    meta.className = "timed-comment-meta";
    meta.textContent = `${dragon.name} · ${reaction.frame_id || "frame"}`;
    const text = document.createElement("p");
    text.textContent = reaction.text || "";

    body.append(meta, text);
    item.append(time, body);
    timedCommentsList.append(item);
  });
}

function buildChatMessage(line) {
  const dragon = dragonForStyle(line.style);
  const message = document.createElement("article");
  message.className = "chat-message";
  if (line.variant) {
    message.classList.add(line.variant);
  }
  message.style.setProperty("--dragon-color", dragon.color);

  const avatar = document.createElement("img");
  avatar.src = dragon.image;
  avatar.alt = "";

  const body = document.createElement("div");
  const meta = document.createElement("div");
  meta.className = "chat-meta";
  meta.textContent = `${dragon.name} · ${dragon.style}`;
  body.append(meta);

  if (line.replyTo) {
    const reply = document.createElement("div");
    reply.className = "chat-reply-context";
    reply.textContent = line.replyTo;
    body.append(reply);
  }

  const text = document.createElement("p");
  text.textContent = line.text;

  body.append(text);
  message.append(avatar, body);
  return message;
}

function appendSystemChatLine(text) {
  const line = document.createElement("div");
  line.className = "chat-system-line";
  line.textContent = text;
  livestreamChat.append(line);
  livestreamChat.scrollTop = livestreamChat.scrollHeight;
}

function validationScoreText(event) {
  const score = Number(event.weighted_score || 0);
  if (score > 0) {
    return `score ${score.toFixed(score % 1 === 0 ? 0 : 1)}`;
  }
  return `style ${event.style_fit}, accuracy ${event.accuracy}, specificity ${event.specificity}`;
}

function validationStatusText(event) {
  const status = event.status === "passed" ? "passed" : "failed";
  const issue = event.issue ? ` · ${event.issue}` : "";
  return `Validation ${status} · ${validationScoreText(event)}${issue}`;
}

function appendValidationEvent(event) {
  livestreamChat.hidden = false;
  if (event.type === "validation_result") {
    animateDragon(event.style);
    livestreamChat.append(buildChatMessage({
      style: event.style,
      text: event.caption || "",
      variant: "validation-attempt",
    }));
    appendSystemChatLine(validationStatusText(event));
    return;
  }
  if (event.type === "validation_reply") {
    animateDragon(event.style);
    livestreamChat.append(buildChatMessage({
      style: event.style,
      text: event.text || "",
      replyTo: event.reply_to_caption || "",
      variant: "validation-reply",
    }));
    livestreamChat.scrollTop = livestreamChat.scrollHeight;
  }
}

function renderValidationEvents(events = []) {
  const nextEvents = events.slice(shownValidationEventCount);
  nextEvents.forEach(appendValidationEvent);
  shownValidationEventCount = events.length;
}

function formatFrameReactionText(event) {
  const time = Number(event.time);
  const text = event.text || "";
  if (!Number.isFinite(time) || time < 0) return text;

  const totalSeconds = Math.floor(time);
  const minutes = String(Math.floor(totalSeconds / 60)).padStart(2, "0");
  const seconds = String(totalSeconds % 60).padStart(2, "0");
  return `[ ${minutes}:${seconds} ] ${text}`;
}

function appendFrameReaction(event) {
  livestreamChat.hidden = false;
  animateDragon(event.style);
  const text = formatFrameReactionText(event);
  livestreamChat.append(buildChatMessage({
    style: event.style,
    text,
    variant: "frame-reaction",
  }));
  livestreamChat.scrollTop = livestreamChat.scrollHeight;
}

function frameReactionKey(event) {
  return [
    event.frame_id || "",
    event.style || "",
    Number(event.time).toFixed(2),
    event.text || "",
  ].join("|");
}

function appendPlaybackFrameReaction(event) {
  const key = frameReactionKey(event);
  if (playedFrameReactionIds.has(key)) return;
  playedFrameReactionIds.add(key);
  appendFrameReaction(event);
}

function stopReactionLoop() {
  if (reactionLoopTimer !== null) {
    clearTimeout(reactionLoopTimer);
    reactionLoopTimer = null;
  }
  hideAllDragonBubbles();
  // Reset the sentinel so any in-flight tickReactionLoop callback self-aborts
  if (activeChatId === "final") {
    activeChatId = "";
  }
}

/**
 * Stream final captions as chat bubbles over the video, looping continuously.
 * @param {Array<{style: string, text: string}>} reactions
 * @param {number} index - current position in the reactions array
 */
function tickReactionLoop(reactions, index) {
  // Bail out if the loop was stopped or superseded (race-condition guard)
  if (activeChatId !== "final" || !reactions.length) return;
  if (index >= reactions.length) return;

  const line = reactions[index];

  animateDragon(line.style);
  showDragonBubble(line.style, line.text, 0);

  reactionLoopTimer = setTimeout(
    () => tickReactionLoop(reactions, index + 1),
    2500,
  );
}

function startReactionLoop(captions) {
  stopReactionLoop();
  hideAllDragonBubbles();
  activeChatId = "final";

  const reactions = Object.entries(captions)
    .filter(([, text]) => text && text.trim())
    .map(([style, text]) => ({ style, text }));

  if (!reactions.length) return;
  tickReactionLoop(reactions, 0);
}



function syncChat() {
  // If the reaction loop is running (post-completion mode), don't interfere
  if (activeChatId === "final") return;
  // If dragons are doing their idle banter, don't stomp on it
  if (waitingForJob) return;

  const now = video.currentTime || 0;
  const wrappers = [...dragonStack.querySelectorAll(".dragon-wrapper")];
  if (!video.paused) {
    const activePlaybackReactions = frameReactions.filter(
      (item) => now >= item.time && now < item.time + 5
    );
    activePlaybackReactions.forEach(appendPlaybackFrameReaction);
  }
  
  wrappers.forEach((wrapper) => {
    const style = wrapper.dataset.style;
    const activeLine = commentary.find(
      (item) => item.style === style && now >= item.start && now <= item.end
    );

    const bubble = wrapper.querySelector(".dragon-bubble");
    if (!bubble) return;

    if (activeLine) {
      if (!bubble.classList.contains("show") || bubble.textContent !== activeLine.text) {
        bubble.textContent = activeLine.text;
        bubble.classList.add("show");
        animateDragon(style);
      }
    } else {
      bubble.classList.remove("show");
    }
  });
}

async function pollJob(jobId) {
  const response = await fetchWithTimeout(`${BASE_URL}/api/jobs/${jobId}`);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || "Could not fetch job status.");
  }

  const job = await response.json();
  setStatus(`${job.status}: ${job.progress || ""}`.trim());
  renderSteps(job.steps || []);
  renderValidationEvents(job.validation_events || []);
  if (job.frame_reactions && job.frame_reactions.length) {
    tabTimedComments.disabled = false;
    renderTimedComments(job.frame_reactions);
  }

  // Enable and render tabs as soon as their data is available
  if (job.frames && job.frames.length && tabFrames.disabled) {
    tabFrames.disabled = false;
    renderFrames(job.frames, job.frame_observations, job.frame_reactions);
  }
  if (job.canonical && Object.keys(job.canonical).length && tabAnalysis.disabled) {
    tabAnalysis.disabled = false;
    renderAnalysis(job.canonical);
  }

  const partialCaptions = job.captions || {};
  if (Object.keys(partialCaptions).length) {
    renderCaptions(partialCaptions);
    if (job.status !== "completed") {
      showApprovedCaptions(partialCaptions);
      clearRightChatAfterAllApprovals(job.styles || selectedStyles(), partialCaptions);
    }
  }

  if (job.status === "completed") {
    clearInterval(pollTimer);
    pollTimer = null;
    waitingForJob = false;
    currentJobId = null;
    clearWaitingDragons();
    setLoading(false);
    commentary = job.commentary || [];
    playedFrameReactionIds = new Set();
    frameReactions = normalizeFrameReactions(job.frame_reactions || []);
    renderDragonStack(job.styles || selectedStyles());
    renderCaptions(job.captions || {});

    // Enable tabs and render content
    tabTimedComments.disabled = false;
    tabFrames.disabled = false;
    tabAnalysis.disabled = false;
    renderTimedComments(job.frame_reactions || []);
    renderFrames(job.frames, job.frame_observations, job.frame_reactions);
    renderAnalysis(job.canonical);

    if (job.playback_url) {
      video.src = `${job.playback_url}?t=${Date.now()}`;
      emptyState.innerHTML = "🐉 The dragons have approved their commentary! Press play ▶ to watch it come alive \u2014 timed comments and all!";
      emptyState.classList.remove("is-hidden");
      emptyState.classList.add("play-notice");
      setStatus("Complete. Press play to hear from the dragons.");
    }

    video.addEventListener("play", () => {
      emptyState.classList.add("is-hidden");
      emptyState.classList.remove("play-notice");
    }, { once: true });

    // Use frame reactions during playback when available; otherwise show final captions.
    const captions = job.captions || {};
    if (frameReactions.length) {
      stopReactionLoop();
      activeChatId = "";
      hideAllDragonBubbles();
      livestreamChat.innerHTML = "";
      livestreamChat.hidden = true;
      clearedChatAfterApprovals = true;
    } else if (Object.keys(captions).length) {
      startReactionLoop(captions);
      livestreamChat.innerHTML = "";
      livestreamChat.hidden = true;
      clearedChatAfterApprovals = true;
    }
    return true;
  }

  if (job.status === "failed") {
    clearInterval(pollTimer);
    pollTimer = null;
    waitingForJob = false;
    clearWaitingDragons();
    setLoading(false);
    setStatus(`Failed: ${job.error || "Unknown error"}`);
    return true;
  }
  return false;
}

function scheduleJobPoll(jobId) {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(async () => {
    try {
      const terminal = await pollJob(jobId);
      if (!terminal) scheduleJobPoll(jobId);
    } catch (error) {
      setStatus(`Waiting for API: ${error.message}`);
      scheduleJobPoll(jobId);
    }
  }, POLL_INTERVAL_MS);
}

phaseAButton.addEventListener("click", async () => {
  const styles = selectedStyles();
  if (!styles.length) {
    setStatus("Select at least one style.");
    return;
  }
  clearInterval(pollTimer);
  clearWaitingDragons();
  stopReactionLoop();
  commentary = [];
  frameReactions = [];
  approvedCaptionText = {};
  clearedChatAfterApprovals = false;
  shownValidationEventCount = 0;
  playedFrameReactionIds = new Set();
  renderDragonStack(styles);
  renderCaptions({});
  renderSteps([]);
  livestreamChat.hidden = true;
  livestreamChat.innerHTML = "";
  activeChatId = "";
  waitingForJob = true;
  startWaitingDragons(styles);
  setLoading(true);
  setStatus("Phase A — submitting video...");
  tabFrames.disabled = true;
  tabAnalysis.disabled = true;
  tabTimedComments.disabled = true;
  tabCommentary.click();
  framesGrid.innerHTML = "";
  timedCommentsList.innerHTML = "";
  analysisJson.textContent = "";
  try {
    const requestId = crypto.randomUUID
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    const created = await createJobWithRetry({
      request_id: requestId,
      video_url: form.video_url.value,
      styles,
      phase_a_only: true,
    });
    currentJobId = created.job_id;
    setStatus(`phase-a queued: ${created.job_id}`);
    const terminal = await pollJob(created.job_id);
    if (!terminal) scheduleJobPoll(created.job_id);
  } catch (error) {
    waitingForJob = false;
    currentJobId = null;
    clearWaitingDragons();
    setLoading(false);
    setStatus(error.message);
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const styles = selectedStyles();
  if (!styles.length) {
    setStatus("Select at least one style.");
    return;
  }

  clearInterval(pollTimer);
  clearWaitingDragons();
  stopReactionLoop();
  commentary = [];
  frameReactions = [];
  approvedCaptionText = {};
  clearedChatAfterApprovals = false;
  shownValidationEventCount = 0;
  playedFrameReactionIds = new Set();
  setPreviewVideo(form.video_url.value);
  renderDragonStack(styles);
  renderCaptions({});
  renderSteps([]);
  livestreamChat.hidden = true;
  livestreamChat.innerHTML = "";
  activeChatId = "";
  waitingForJob = true;
  startWaitingDragons(styles);
  setLoading(true);
  setStatus("Submitting video...");

  // Disable and reset tabs
  tabFrames.disabled = true;
  tabAnalysis.disabled = true;
  tabTimedComments.disabled = true;
  tabCommentary.click();
  framesGrid.innerHTML = "";
  timedCommentsList.innerHTML = "";
  analysisJson.textContent = "";

  try {
    const requestId = crypto.randomUUID
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    const created = await createJobWithRetry({
      request_id: requestId,
      video_url: form.video_url.value,
      styles,
      use_lora: Boolean(form.use_lora && !form.use_lora.disabled && form.use_lora.checked),
      unrepeated_topic: form.unrepeated_topic && form.unrepeated_topic.checked,
    });
    currentJobId = created.job_id;
    setStatus(`queued: ${created.job_id}`);
    const terminal = await pollJob(created.job_id);
    if (!terminal) scheduleJobPoll(created.job_id);
  } catch (error) {
    waitingForJob = false;
    currentJobId = null;
    clearWaitingDragons();
    setLoading(false);
    setStatus(error.message);
  }
});

form.addEventListener("change", (event) => {
  if (event.target.matches('input[name="styles"]')) {
    const styles = selectedStyles();
    renderDragonStack();
    if (waitingForJob) {
      startWaitingDragons(styles);
    }
  }
});

loadDragonProfiles();

video.addEventListener("timeupdate", syncChat);
video.addEventListener("seeked", () => {
  playedFrameReactionIds = new Set();
  syncChat();
});
video.addEventListener("play", syncChat);
