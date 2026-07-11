const form = document.querySelector("#job-form");
const statusLine = document.querySelector("#status-line");
const submitButton = document.querySelector("#submit-button");
const video = document.querySelector("#video-player");
const emptyState = document.querySelector("#empty-state");
const bubble = document.querySelector("#speech-bubble");
const speakerLabel = document.querySelector("#speaker-label");
const commentaryText = document.querySelector("#commentary-text");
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
let activeLineId = "";
let pollTimer = null;

const styleLabels = {
  formal: "Formal",
  sarcastic: "Sarcastic",
  humorous_tech: "Tech humor",
  humorous_non_tech: "Everyday humor",
};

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

function setStatus(message) {
  statusLine.textContent = message;
}

function setLoading(isLoading) {
  submitButton.disabled = isLoading;
  submitButton.textContent = isLoading ? "Processing..." : "Run commentary";
}

function renderCaptions(captions) {
  captionList.innerHTML = "";
  Object.entries(captions || {}).forEach(([style, text]) => {
    const card = document.createElement("article");
    card.className = "caption-card";
    card.innerHTML = `<h3>${styleLabels[style] || style}</h3><p></p>`;
    card.querySelector("p").textContent = text;
    captionList.append(card);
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

function syncBubble() {
  const now = video.currentTime || 0;
  const line = commentary.find((item) => now >= item.start && now <= item.end);

  if (!line) {
    bubble.hidden = true;
    activeLineId = "";
    return;
  }

  const lineId = `${line.start}-${line.end}-${line.text}`;
  if (lineId !== activeLineId) {
    speakerLabel.textContent = `${line.speaker} / ${styleLabels[line.style] || line.style}`;
    commentaryText.textContent = line.text;
    activeLineId = lineId;
  }
  bubble.hidden = false;
}

async function pollJob(jobId) {
  const response = await fetch(`/api/jobs/${jobId}`);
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
    setLoading(false);
    commentary = job.commentary || [];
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
    return;
  }

  if (job.status === "failed") {
    clearInterval(pollTimer);
    pollTimer = null;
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
  commentary = [];
  renderCaptions({});
  renderSteps([]);
  bubble.hidden = true;
  activeLineId = "";
  setLoading(true);
  setStatus("Submitting video...");
  
  // Disable and reset tabs
  tabFrames.disabled = true;
  tabAnalysis.disabled = true;
  tabCommentary.click();
  framesGrid.innerHTML = "";
  analysisJson.textContent = "";

  try {
    const response = await fetch("/api/jobs", {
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
    setLoading(false);
    setStatus(error.message);
  }
});

video.addEventListener("timeupdate", syncBubble);
video.addEventListener("seeked", syncBubble);
video.addEventListener("play", syncBubble);
