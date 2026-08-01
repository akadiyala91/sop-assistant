/**
 * SOP Compliance Assistant – frontend logic
 */

let currentRawState = null;

// ── DOM refs ──
const views = document.querySelectorAll(".view");
const navItems = document.querySelectorAll(".nav-item");
const questionInput = document.getElementById("question-input");
const submitBtn = document.getElementById("submit-btn");
const btnText = submitBtn.querySelector(".btn-text");
const btnSpinner = submitBtn.querySelector(".btn-spinner");
const resultsEl = document.getElementById("results");
const pipelineViz = document.getElementById("pipeline-viz");
const errorBanner = document.getElementById("error-banner");
const humanReviewPanel = document.getElementById("human-review-panel");
const approveBtn = document.getElementById("approve-btn");
const rejectBtn = document.getElementById("reject-btn");

// ── Navigation ──
navItems.forEach((btn) => {
  btn.addEventListener("click", () => {
    const view = btn.dataset.view;
    navItems.forEach((b) => b.classList.toggle("active", b === btn));
    views.forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
    if (view === "audit") loadAuditTrail();
    if (view === "docs") loadSopLibrary();
  });
});

// ── Sample questions ──
document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    questionInput.value = btn.dataset.q;
    questionInput.focus();
  });
});

document.getElementById("refresh-audit-btn")?.addEventListener("click", loadAuditTrail);

// ── Submit query ──
submitBtn.addEventListener("click", runQuery);
questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) runQuery();
});

async function runQuery() {
  const question = questionInput.value.trim();
  if (!question) return;

  hideError();
  setLoading(true);
  resultsEl.classList.add("hidden");
  pipelineViz.classList.remove("hidden");
  resetPipeline();

  try {
    animatePipeline();

    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    const json = await res.json();
    if (!res.ok) throw new Error(json.detail || "Request failed");

    currentRawState = json.raw_state;
    renderResults(json.data);
    markPipelineDone(json.data);
  } catch (err) {
    showError(err.message);
    pipelineViz.classList.add("hidden");
  } finally {
    setLoading(false);
  }
}

function setLoading(on) {
  submitBtn.disabled = on;
  btnText.textContent = on ? "Running..." : "Run Pipeline";
  btnSpinner.classList.toggle("hidden", !on);
}

// ── Pipeline animation ──
function resetPipeline() {
  pipelineViz.querySelectorAll(".pipeline-step").forEach((s) => {
    s.classList.remove("active", "done");
  });
}

function animatePipeline() {
  const steps = ["router", "retrieve", "draft", "guardrail"];
  let i = 0;

  const tick = () => {
    if (i > 0) {
      const prev = pipelineViz.querySelector(`[data-step="${steps[i - 1]}"]`);
      if (prev) { prev.classList.remove("active"); prev.classList.add("done"); }
    }
    if (i < steps.length) {
      const cur = pipelineViz.querySelector(`[data-step="${steps[i]}"]`);
      if (cur) cur.classList.add("active");
      i++;
      setTimeout(tick, 600);
    }
  };
  tick();
}

function markPipelineDone(data) {
  pipelineViz.querySelectorAll(".pipeline-step").forEach((s) => {
    s.classList.remove("active");
    s.classList.add("done");
  });

  // Show correct path (general vs retrieve)
  const isGeneral = data.skip_retrieval;
  pipelineViz.querySelectorAll(".retrieve-only").forEach((el) => {
    el.classList.toggle("hidden", isGeneral);
  });
  pipelineViz.querySelector(".general-only")?.classList.toggle("hidden", !isGeneral);
}

// ── Render results ──
function renderResults(data) {
  resultsEl.classList.remove("hidden");

  // Answer
  const answerEl = document.getElementById("answer-content");
  const draft = data.draft_answer || "_No answer generated._";
  answerEl.innerHTML = marked.parse(draft, { breaks: true });

  // Status badge
  const badge = document.getElementById("status-badge");
  const status = data.review_status || "pending";
  badge.textContent = formatStatus(status);
  badge.className = "status-badge " + statusClass(status);

  // Meta
  document.getElementById("meta-classification").textContent =
    data.classification || "—";
  document.getElementById("meta-path").textContent =
    (data.path || []).join(" → ");

  const conf = data.confidence_score;
  document.getElementById("meta-confidence").textContent =
    conf != null ? conf.toFixed(2) : "—";
  document.getElementById("confidence-bar").style.width =
    conf != null ? `${Math.round(conf * 100)}%` : "0%";

  // Sources
  const chunks = data.retrieved_chunks || [];
  document.getElementById("source-count").textContent = chunks.length;
  const sourcesList = document.getElementById("sources-list");
  sourcesList.innerHTML = "";

  if (chunks.length === 0) {
    sourcesList.innerHTML = '<p style="color:var(--text-muted);font-size:0.85rem">No SOP sources retrieved (general question path).</p>';
  } else {
    chunks.forEach((c, i) => {
      const item = document.createElement("div");
      item.className = "source-item";
      item.innerHTML = `
        <div class="source-header">
          <div>
            <div class="source-title">${esc(c.document_title)}</div>
            <div class="source-meta">${esc(c.section)} · v${esc(c.version)} · ${esc(c.department)}</div>
          </div>
          <span class="score-pill">${c.relevance_score.toFixed(3)}</span>
        </div>
        <div class="source-body">${esc(c.content)}</div>
      `;
      item.querySelector(".source-header").addEventListener("click", () => {
        item.classList.toggle("open");
      });
      sourcesList.appendChild(item);
    });
  }

  // Human review
  if (status === "requires_human_review") {
    humanReviewPanel.classList.remove("hidden");
  } else {
    humanReviewPanel.classList.add("hidden");
  }
}

function formatStatus(s) {
  const map = {
    auto_approved: "Auto Approved",
    requires_human_review: "Needs Review",
    human_approved: "Human Approved",
    human_rejected: "Human Rejected",
    pending: "Pending",
  };
  return map[s] || s;
}

function statusClass(s) {
  if (s === "auto_approved" || s === "human_approved") return "approved";
  if (s === "requires_human_review") return "review";
  if (s === "human_rejected") return "rejected";
  return "pending";
}

// ── Human review ──
approveBtn.addEventListener("click", () => submitReview("approve"));
rejectBtn.addEventListener("click", () => submitReview("reject"));

async function submitReview(decision) {
  if (!currentRawState) return;

  approveBtn.disabled = true;
  rejectBtn.disabled = true;

  try {
    const res = await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ result: currentRawState, decision }),
    });
    const json = await res.json();
    if (!res.ok) throw new Error(json.detail || "Review failed");

    currentRawState = json.raw_state || json.data;
    renderResults(json.data);
    humanReviewPanel.innerHTML = `
      <div class="review-header">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
        <div>
          <h3>Review Recorded</h3>
          <p>Decision <strong>${decision}</strong> logged to audit trail.</p>
        </div>
      </div>`;
    humanReviewPanel.classList.remove("hidden");
  } catch (err) {
    showError(err.message);
  } finally {
    approveBtn.disabled = false;
    rejectBtn.disabled = false;
  }
}

// ── Audit trail ──
async function loadAuditTrail() {
  const container = document.getElementById("audit-timeline");
  container.innerHTML = '<p class="audit-empty">Loading...</p>';

  try {
    const res = await fetch("/api/audit?limit=100");
    const json = await res.json();
    const entries = json.entries || [];

    if (entries.length === 0) {
      container.innerHTML = '<p class="audit-empty">No audit entries yet. Run a query to generate logs.</p>';
      return;
    }

    container.innerHTML = entries.map((e) => `
      <div class="audit-entry">
        <span class="audit-time">${esc(formatTime(e.timestamp))}</span>
        <span class="audit-agent">${esc(e.agent)}</span>
        <div class="audit-detail">
          ${e.routing_decision ? `<strong>${esc(e.routing_decision)}</strong> · ` : ""}
          ${esc(e.output_summary || e.input_summary || "")}
          ${e.confidence_score != null ? ` · confidence: ${e.confidence_score}` : ""}
        </div>
      </div>
    `).join("");
  } catch {
    container.innerHTML = '<p class="audit-empty">Failed to load audit trail.</p>';
  }
}

// ── SOP library ──
async function loadSopLibrary() {
  const grid = document.getElementById("docs-grid");
  grid.innerHTML = '<p class="audit-empty">Loading...</p>';

  try {
    const res = await fetch("/api/sops");
    const json = await res.json();
    const docs = json.documents || [];

    grid.innerHTML = docs.map((d) => `
      <div class="doc-card">
        <h4>${esc(d.title)}</h4>
        <p>${esc(d.filename)}</p>
      </div>
    `).join("");
  } catch {
    grid.innerHTML = '<p class="audit-empty">Failed to load SOP library.</p>';
  }
}

// ── Helpers ──
function esc(str) {
  const d = document.createElement("div");
  d.textContent = str ?? "";
  return d.innerHTML;
}

function formatTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return d.toLocaleString(undefined, {
    month: "short", day: "numeric",
    hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
}

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function hideError() {
  errorBanner.classList.add("hidden");
}
