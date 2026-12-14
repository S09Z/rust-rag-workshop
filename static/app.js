const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const modelInfo = document.getElementById("model-info");
const dropzone = document.getElementById("dropzone");
const pdfInput = document.getElementById("pdf-input");
const uploadStatus = document.getElementById("upload-status");
const docList = document.getElementById("doc-list");
const filterAllBtn = document.getElementById("filter-all-btn");
const activeFilter = document.getElementById("active-filter");
const topKSelect = document.getElementById("top-k-select");
const messagesEl = document.getElementById("messages");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");

let selectedDocId = null;
let documents = [];

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.ollama_reachable) {
      statusDot.className = "status-dot ok";
      statusText.textContent = "Ollama Connected";
      modelInfo.innerHTML = `Embed: <code>${escapeHtml(data.embed_model)}</code><br>Chat: <code>${escapeHtml(data.chat_model)}</code>`;
    } else {
      statusDot.className = "status-dot err";
      statusText.textContent = "Ollama Offline";
      modelInfo.textContent = data.error || "Run `ollama serve` to enable RAG.";
    }
  } catch {
    statusDot.className = "status-dot err";
    statusText.textContent = "Server Unreachable";
    modelInfo.textContent = "";
  }
}

async function loadDocuments() {
  const res = await fetch("/api/documents");
  documents = await res.json();
  renderDocuments();
}

function renderDocuments() {
  if (documents.length === 0) {
    docList.innerHTML = '<li class="empty-state">No PDFs indexed yet.</li>';
    selectedDocId = null;
    updateFilterLabel();
    return;
  }

  docList.innerHTML = "";
  for (const doc of documents) {
    const li = document.createElement("li");
    li.className = `doc-item ${selectedDocId === doc.id ? "selected" : ""}`;

    const meta = document.createElement("div");
    meta.className = "doc-meta";
    meta.innerHTML = `
      <span class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</span>
      <span class="doc-chunks">${doc.chunk_count} chunks</span>
    `;
    meta.addEventListener("click", () => {
      selectedDocId = selectedDocId === doc.id ? null : doc.id;
      renderDocuments();
      updateFilterLabel();
    });

    const delBtn = document.createElement("button");
    delBtn.className = "btn-delete";
    delBtn.title = "Remove document";
    delBtn.textContent = "✕";
    delBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await deleteDocument(doc.id);
    });

    li.appendChild(meta);
    li.appendChild(delBtn);
    docList.appendChild(li);
  }
  updateFilterLabel();
}

function updateFilterLabel() {
  const doc = documents.find((d) => d.id === selectedDocId);
  if (doc) {
    activeFilter.innerHTML = `Searching in: <strong>${escapeHtml(doc.filename)}</strong>`;
  } else {
    activeFilter.innerHTML = "Searching across: <strong>All Documents</strong>";
  }
}

async function deleteDocument(id) {
  await fetch(`/api/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (selectedDocId === id) selectedDocId = null;
  await loadDocuments();
}

async function uploadPdf(file) {
  if (!file) return;
  uploadStatus.className = "upload-status";
  uploadStatus.textContent = `Indexing "${file.name}" (extracting & embedding)...`;

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/documents", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Upload failed");
    }
    uploadStatus.className = "upload-status success";
    uploadStatus.textContent = `Indexed "${data.document.filename}" (${data.document.chunk_count} chunks, ${data.extracted_chars} chars).`;
    await loadDocuments();
  } catch (err) {
    uploadStatus.className = "upload-status error";
    uploadStatus.textContent = err.message;
  }
}

function appendMessage(role, text, sources = []) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  wrapper.appendChild(bubble);

  if (sources && sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources-details";

    const summary = document.createElement("summary");
    summary.textContent = `Retrieved Sources (${sources.length} chunks)`;
    details.appendChild(summary);

    sources.forEach((src, idx) => {
      const item = document.createElement("div");
      item.className = "source-item";
      item.innerHTML = `
        <div class="source-header">
          <span>[Source ${idx + 1}] ${escapeHtml(src.filename)} (chunk #${src.chunk_index + 1})</span>
          <span>score: ${src.score.toFixed(3)}</span>
        </div>
        <div class="source-text">${escapeHtml(src.text)}</div>
      `;
      details.appendChild(item);
    });

    wrapper.appendChild(details);
  }

  messagesEl.appendChild(wrapper);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return wrapper;
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  appendMessage("user", question);
  questionInput.value = "";
  sendBtn.disabled = true;

  const thinkingEl = appendMessage("assistant", "Searching chunks and generating answer...");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: Number(topKSelect.value),
        doc_id: selectedDocId,
      }),
    });
    const data = await res.json();
    thinkingEl.remove();

    if (!res.ok) {
      appendMessage("assistant", `Error: ${data.error || "Failed to generate answer"}`);
    } else {
      appendMessage("assistant", data.answer, data.sources);
    }
  } catch (err) {
    thinkingEl.remove();
    appendMessage("assistant", `Network error: ${err.message}`);
  } finally {
    sendBtn.disabled = false;
    questionInput.focus();
  }
});

// File picker & drag-and-drop
pdfInput.addEventListener("change", (e) => {
  uploadPdf(e.target.files[0]);
  pdfInput.value = "";
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) uploadPdf(file);
});

filterAllBtn.addEventListener("click", () => {
  selectedDocId = null;
  renderDocuments();
});

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// Initial load
checkHealth();
loadDocuments();
