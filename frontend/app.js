const steps = [
  ["upload", "MOV upload"],
  ["extract_audio", "Audio extraction"],
  ["restructure", "Sound restructuring"],
  ["transcribe", "Qwen ASR"],
  ["summarize", "Ollama summary"],
];

const dag = document.querySelector("#dag");
const form = document.querySelector("#upload-form");
const fileInput = document.querySelector("#file-input");
const jobLabel = document.querySelector("#job-label");
const jobStatus = document.querySelector("#job-status");
const summaryOutput = document.querySelector("#summary-output");
const transcriptOutput = document.querySelector("#transcript-output");
const summaryDownload = document.querySelector("#summary-download");
const transcriptDownload = document.querySelector("#transcript-download");
const summaryPreview = document.querySelector("#summary-preview");
const transcriptPreview = document.querySelector("#transcript-preview");
const artifactModal = document.querySelector("#artifact-modal");
const modalTitle = document.querySelector("#modal-title");
const modalBody = document.querySelector("#modal-body");

const stepArtifacts = {
  upload: { key: "input_video", title: "Source video", kind: "video" },
  extract_audio: { key: "raw_audio", title: "Extracted audio", kind: "audio" },
  restructure: { key: "restructured_audio", title: "Restructured audio", kind: "audio" },
  transcribe: { key: "transcript", title: "Transcript", kind: "text" },
  summarize: { key: "summary", title: "Summary", kind: "text" },
};

let activeJobId = null;
let pollTimer = null;

function renderDag(job) {
  const byKey = new Map((job?.steps || []).map((step) => [step.key, step]));
  dag.innerHTML = "";

  for (const [key, title] of steps) {
    const step = byKey.get(key) || { status: "pending", detail: "" };
    const artifact = job?.artifacts?.[stepArtifacts[key]?.key];
    const artifactMeta = stepArtifacts[key];
    const hasArtifact = Boolean(artifact && artifactMeta);
    const node = document.createElement("div");
    node.className = `node ${step.status}`;
    node.innerHTML = `
      <span class="node-title">${title}</span>
      <span class="pill">${step.status}</span>
      <p class="node-detail">${escapeHtml(step.detail || "")}</p>
      <div class="node-actions ${hasArtifact ? "" : "hidden"}">
        <button
          type="button"
          class="ghost-button preview-button"
          data-artifact-url="${artifact ? artifactUrl(job.id, stepArtifacts[key].key) : ""}"
          data-artifact-kind="${artifactMeta?.kind || ""}"
          data-artifact-title="${escapeHtml(artifactMeta?.title || title)}"
        >
          Preview
        </button>
        <a class="artifact-link" href="${artifact ? artifactUrl(job.id, stepArtifacts[key].key) : "#"}" download>
          Download
        </a>
      </div>
    `;
    dag.appendChild(node);
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function artifactUrl(jobId, key) {
  return `/api/jobs/${jobId}/artifacts/${key}`;
}

function closeModal() {
  artifactModal.classList.add("hidden");
  artifactModal.setAttribute("aria-hidden", "true");
  modalTitle.textContent = "Preview";
  modalBody.innerHTML = "";
}

async function openPreview({ title, kind, url }) {
  modalTitle.textContent = title;
  modalBody.innerHTML = "";

  if (kind === "text") {
    modalBody.innerHTML = `<pre class="modal-pre">Loading...</pre>`;
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error("Preview unavailable");
    }
    const text = await response.text();
    modalBody.innerHTML = `<pre class="modal-pre">${escapeHtml(text)}</pre>`;
  } else if (kind === "audio") {
    modalBody.innerHTML = `
      <audio class="modal-media" controls autoplay src="${url}"></audio>
      <a class="artifact-link modal-download" href="${url}" download>Download</a>
    `;
  } else if (kind === "video") {
    modalBody.innerHTML = `
      <video class="modal-media" controls autoplay playsinline src="${url}"></video>
      <a class="artifact-link modal-download" href="${url}" download>Download</a>
    `;
  } else {
    modalBody.innerHTML = `<pre class="modal-pre">Unknown artifact type.</pre>`;
  }

  artifactModal.classList.remove("hidden");
  artifactModal.setAttribute("aria-hidden", "false");
}

function updateOutputs(job) {
  jobLabel.textContent = job ? `${job.filename} (${job.id})` : "No job yet";
  jobStatus.textContent = job ? job.status : "Idle";
  summaryOutput.textContent = job?.summary || (job?.error ? `Failed: ${job.error}` : "Waiting for summary...");
  transcriptOutput.textContent = job?.transcript || "";

  const summaryUrl = job?.artifacts?.summary ? artifactUrl(job.id, "summary") : "";
  const transcriptUrl = job?.artifacts?.transcript ? artifactUrl(job.id, "transcript") : "";

  summaryDownload.classList.toggle("hidden", !summaryUrl);
  transcriptDownload.classList.toggle("hidden", !transcriptUrl);
  summaryPreview.classList.toggle("hidden", !summaryUrl);
  transcriptPreview.classList.toggle("hidden", !transcriptUrl);

  if (summaryUrl) {
    summaryDownload.href = summaryUrl;
    summaryPreview.dataset.artifactUrl = summaryUrl;
  }
  if (transcriptUrl) {
    transcriptDownload.href = transcriptUrl;
    transcriptPreview.dataset.artifactUrl = transcriptUrl;
  }
}

async function pollJob() {
  if (!activeJobId) return;
  const response = await fetch(`/api/jobs/${activeJobId}`);
  const job = await response.json();
  renderDag(job);
  updateOutputs(job);

  if (["completed", "failed"].includes(job.status)) {
    clearInterval(pollTimer);
    pollTimer = null;
    form.querySelector("button").disabled = false;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;

  const data = new FormData();
  data.append("file", file);

  form.querySelector("button").disabled = true;
  summaryOutput.textContent = "Uploading...";
  transcriptOutput.textContent = "";

  const response = await fetch("/api/jobs", {
    method: "POST",
    body: data,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: "Upload failed" }));
    summaryOutput.textContent = error.detail || "Upload failed";
    form.querySelector("button").disabled = false;
    return;
  }

  const job = await response.json();
  activeJobId = job.id;
  renderDag(job);
  updateOutputs(job);
  clearInterval(pollTimer);
  pollTimer = setInterval(pollJob, 1500);
  pollJob();
});

dag.addEventListener("click", async (event) => {
  const previewButton = event.target.closest(".preview-button");
  if (!previewButton) return;
  const { artifactUrl: url, artifactKind: kind, artifactTitle: title } = previewButton.dataset;
  if (!url || !kind) return;
  try {
    await openPreview({ title: title || "Preview", kind, url });
  } catch (error) {
    modalTitle.textContent = title || "Preview";
    modalBody.innerHTML = `<pre class="modal-pre">${escapeHtml(error.message || "Preview unavailable")}</pre>`;
    artifactModal.classList.remove("hidden");
    artifactModal.setAttribute("aria-hidden", "false");
  }
});

summaryPreview.addEventListener("click", () => {
  const url = summaryPreview.dataset.artifactUrl;
  if (url) {
    openPreview({ title: "Summary", kind: "text", url }).catch(() => {
      modalTitle.textContent = "Summary";
      modalBody.innerHTML = `<pre class="modal-pre">Preview unavailable.</pre>`;
      artifactModal.classList.remove("hidden");
      artifactModal.setAttribute("aria-hidden", "false");
    });
  }
});

transcriptPreview.addEventListener("click", () => {
  const url = transcriptPreview.dataset.artifactUrl;
  if (url) {
    openPreview({ title: "Transcript", kind: "text", url }).catch(() => {
      modalTitle.textContent = "Transcript";
      modalBody.innerHTML = `<pre class="modal-pre">Preview unavailable.</pre>`;
      artifactModal.classList.remove("hidden");
      artifactModal.setAttribute("aria-hidden", "false");
    });
  }
});

artifactModal.addEventListener("click", (event) => {
  if (event.target.matches("[data-modal-close]")) {
    closeModal();
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !artifactModal.classList.contains("hidden")) {
    closeModal();
  }
});

renderDag(null);
