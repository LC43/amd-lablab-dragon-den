const form = document.querySelector("#job-form");
const statusLine = document.querySelector("#status-line");
const submitButton = document.querySelector("#submit-button");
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
const tabFrames = document.querySelector("#tab-frames");
const tabAnalysis = document.querySelector("#tab-analysis");
const lightbox = document.querySelector("#lightbox");
const lightboxImg = document.querySelector("#lightbox-img");

let commentary = [];
let activeChatId = "";
let pollTimer = null;
let syncChatTimer = null;
let reactionLoopTimer = null;
let dragonProfiles = {};
let waitingForJob = false;
const dragonIdleTimers = new Map();
const dragonAnimationTimers = new Map();
submitButton.disabled = true;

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

async function loadDragonProfiles() {
  try {
    const response = await fetch(BASE_URL + "/api/dragons");
    if (!response.ok) {
      throw new Error("Could not load dragon profiles.");
    }
    const profiles = await response.json();
    renderDragonOptions(profiles);
    submitButton.disabled = false;
  } catch (error) {
    setStatus(error.message);
  }
}

function setStatus(message) {
  statusLine.textContent = message;
}

function setLoading(isLoading) {
  submitButton.disabled = isLoading;
  submitButton.textContent = isLoading ? "Processing..." : "Run commentary";
}

function randomDelay() {
  return 5000 + Math.floor(Math.random() * 4000);
}

function randomItem(items) {
  return items[Math.floor(Math.random() * items.length)];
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

  // Pick eligible dragons (selected + has canned responses)
  const eligible = styles.filter((s) => {
    const d = dragonForStyle(s);
    return d.cannedResponses && d.cannedResponses.length;
  });
  if (!eligible.length) return;

  const style = randomItem(eligible);
  const dragon = dragonForStyle(style);
  animateDragon(style);
  appendIdleChatMessage(style, randomItem(dragon.cannedResponses));

  const timer = setTimeout(() => idleLoopTick(styles), randomDelay());
  // Store under a fixed key so clearWaitingDragons can still cancel it
  dragonIdleTimers.set("__loop__", timer);
}

function startWaitingDragons(styles = selectedStyles()) {
  clearWaitingDragons();
  hideAllDragonBubbles();
  livestreamChat.innerHTML = "";
  activeChatId = "";

  // Kick off after a short stagger so the page feels snappy first
  const timer = setTimeout(() => idleLoopTick(styles), 800);
  dragonIdleTimers.set("__loop__", timer);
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

function renderFrames(frames) {
  framesGrid.innerHTML = "";
  if (!frames || !frames.length) {
    framesGrid.innerHTML = '<p class="empty-message">No frames extracted for this run.</p>';
    return;
  }

  frames.forEach((src) => {
    const card = document.createElement("div");
    card.className = "frame-card";
    card.role = "button";
    card.tabIndex = 0;

    const filename = src.split("/").pop();
    const label = filename.split(".")[0];

    card.innerHTML = `
      <img src="${src}" alt="Frame ${label}">
      <span>Frame ${label}</span>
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

function buildChatMessage(line) {
  const dragon = dragonForStyle(line.style);
  const message = document.createElement("article");
  message.className = "chat-message";
  message.style.setProperty("--dragon-color", dragon.color);

  const avatar = document.createElement("img");
  avatar.src = dragon.image;
  avatar.alt = "";

  const body = document.createElement("div");
  const meta = document.createElement("div");
  meta.className = "chat-meta";
  meta.textContent = `${dragon.name} · ${dragon.style}`;

  const text = document.createElement("p");
  text.textContent = line.text;

  body.append(meta, text);
  message.append(avatar, body);
  return message;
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
  const response = await fetch(`${BASE_URL}/api/jobs/${jobId}`);
  if (!response.ok) {
    throw new Error("Could not fetch job status.");
  }

  const job = await response.json();
  setStatus(`${job.status}: ${job.progress || ""}`.trim());
  renderSteps(job.steps || []);

  // Enable and render tabs as soon as their data is available
  if (job.frames && job.frames.length && tabFrames.disabled) {
    tabFrames.disabled = false;
    renderFrames(job.frames);
  }
  if (job.canonical && Object.keys(job.canonical).length && tabAnalysis.disabled) {
    tabAnalysis.disabled = false;
    renderAnalysis(job.canonical);
  }

  if (job.status === "completed") {
    clearInterval(pollTimer);
    pollTimer = null;
    waitingForJob = false;
    clearWaitingDragons();
    setLoading(false);
    commentary = job.commentary || [];
    renderDragonStack(job.styles || selectedStyles());
    renderCaptions(job.captions || {});

    // Enable tabs and render content
    tabFrames.disabled = false;
    tabAnalysis.disabled = false;
    renderFrames(job.frames);
    renderAnalysis(job.canonical);

    if (job.playback_url) {
      video.src = `${job.playback_url}?t=${Date.now()}`;
      emptyState.classList.add("is-hidden");
      setStatus("Complete. Press play to hear from the dragons.");
    }

    // Stream the final captions as chat bubbles over the video
    const captions = job.captions || {};
    if (Object.keys(captions).length) {
      startReactionLoop(captions);
    }
    return;
  }

  if (job.status === "failed") {
    clearInterval(pollTimer);
    pollTimer = null;
    waitingForJob = false;
    clearWaitingDragons();
    setLoading(false);
    setStatus(`Failed: ${job.error || "Unknown error"}`);
  }
}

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
  tabCommentary.click();
  framesGrid.innerHTML = "";
  analysisJson.textContent = "";

  try {
    const response = await fetch(BASE_URL + "/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_url: form.video_url.value,
        styles,
      }),
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || "Could not create job.");
    }

    const created = await response.json();
    setStatus(`queued: ${created.job_id}`);
    pollTimer = setInterval(() => {
      pollJob(created.job_id).catch((error) => {
        clearInterval(pollTimer);
        pollTimer = null;
        setLoading(false);
        setStatus(error.message);
      });
    }, 1800);
    await pollJob(created.job_id);
  } catch (error) {
    waitingForJob = false;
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
video.addEventListener("seeked", syncChat);
video.addEventListener("play", syncChat);
