"use strict";

const $ = (id) => document.getElementById(id);
let conversation = null;
let busy = false;

/** Create an element. Text is always added as text, never as HTML. */
function el(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(options)) {
    if (key === "onclick") node.addEventListener("click", value);
    else if (key.startsWith("aria-")) node.setAttribute(key, value);
    else node[key] = value;
  }
  node.append(...children);
  return node;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The server does not answer. Check that it is still running.");
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data && data.detail;
    throw new Error(typeof detail === "string" ? detail : "The request is not valid.");
  }
  return data;
}

const post = (path, body) =>
  request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/* ---------- documents ---------- */

async function loadDocuments() {
  const [health, documents] = await Promise.all([request("/health"), request("/documents")]);
  $("engine").textContent = `Engine: ${health.engine}. ${health.documents} documents, ${health.chunks} chunks`;
  $("documents-empty").hidden = documents.length > 0;
  $("documents").replaceChildren(
    ...documents.map((item) =>
      el("li", { className: "item" },
        el("span", { title: item.name }, item.name),
        el("small", { title: "Chunks" }, String(item.chunks)),
        el("button", {
          type: "button",
          "aria-label": `Remove ${item.name}`,
          onclick: () => changeDocuments(() => request(`/documents/${encodeURIComponent(item.name)}`, { method: "DELETE" })),
        }, "Remove"))),
  );
}

async function changeDocuments(action) {
  const errors = [];
  $("documents-status").textContent = "Working";
  try {
    const result = await action();
    if (Array.isArray(result)) errors.push(...result.filter((item) => typeof item === "string"));
    await loadDocuments();
  } catch (error) {
    errors.push(error.message);
  }
  $("documents-status").textContent = errors.join(" ");
}

$("file").addEventListener("change", () => {
  const files = [...$("file").files];
  changeDocuments(async () => {
    const errors = [];
    for (const file of files) {
      const body = new FormData();
      body.append("file", file);
      try {
        await request("/documents", { method: "POST", body });
      } catch (error) {
        errors.push(`${file.name}: ${error.message}.`);
      }
    }
    $("file").value = "";
    return errors;
  });
});
$("samples").addEventListener("click", () => changeDocuments(() => post("/documents/samples", {})));

/* ---------- answers ---------- */

/** Replace [1] with a button that opens its source. */
function withCitations(text, sources) {
  return text.split(/(\[\d+\])/).map((part) => {
    const source = /^\[\d+\]$/.test(part) ? sources.get(Number(part.slice(1, -1))) : null;
    if (!source) return part;
    return el("button", {
      type: "button",
      className: "cite",
      "aria-label": `Open source ${part}`,
      onclick: () => {
        source.open = true;
        source.scrollIntoView({ block: "nearest" });
      },
    }, part);
  });
}

function describeStep(step) {
  const time = step.ms === undefined ? "" : ` (${step.ms < 1000 ? `${Math.round(step.ms)} ms` : `${(step.ms / 1000).toFixed(1)} s`})`;
  if (step.type === "search") return el("li", {}, `Search: "${step.query}", ${step.results.length} sections${time}`);
  if (step.type === "model") return el("li", {}, `Model: ${step.decision}${time}`);
  if (step.type === "tool") {
    const call = `${step.name}(${JSON.stringify(step.arguments)})`;
    return el("li", {}, "Tool: ", el("code", {}, call), " returned ", el("code", {}, JSON.stringify(step.result)));
  }
  return el("li", {}, `${step.type === "warning" ? "Warning" : "Refusal"}: ${step.reason}`);
}

function renderAnswer(result) {
  const sources = new Map(
    result.citations.map((item) => [
      item.number,
      el("details", { className: "source" },
        el("summary", {}, `[${item.number}] ${item.document}, ${item.section}`),
        el("pre", {}, item.text)),
    ]),
  );
  const warnings = result.trace.filter((step) => step.type === "warning");
  return el("div", { className: result.refused ? "answer refused" : "answer" },
    el("p", {}, ...withCitations(result.answer, sources)),
    ...warnings.map((step) => el("p", { className: "warning" }, `${step.reason}.`)),
    ...sources.values(),
    el("details", {},
      el("summary", {}, `Steps (${result.trace.length})`),
      el("ol", {}, ...result.trace.map(describeStep))));
}

function show(node) {
  $("welcome").hidden = true;
  $("messages").append(node);
  node.scrollIntoView({ block: "end" });
  return node;
}

function setBusy(value) {
  busy = value;
  $("send").disabled = value;
  $("new").disabled = value;
}

async function ask(question) {
  if (busy) return;
  setBusy(true);
  show(el("div", { className: "question" }, question));
  const waiting = show(el("p", { className: "waiting" }, "Reading the documents. A local model can need a few minutes."));
  try {
    const result = await post($("tools").checked ? "/agent" : "/ask", { question, conversation });
    conversation = result.conversation;
    waiting.remove();
    show(renderAnswer(result));
    $("question").value = "";
    await loadConversations();
  } catch (error) {
    waiting.className = "error";
    waiting.textContent = error.message;
  } finally {
    setBusy(false);
    $("question").focus();
  }
}

$("ask").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (question.length >= 3) ask(question);
});
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("ask").requestSubmit();
  }
});
$("examples").addEventListener("click", (event) => {
  if (event.target instanceof HTMLButtonElement) ask(event.target.textContent);
});

/* ---------- conversations ---------- */

async function loadConversations() {
  const items = await request("/conversations");
  $("conversations").replaceChildren(
    ...items.map((item) =>
      el("li", { className: "item" },
        el("button", {
          type: "button",
          className: "open",
          title: item.title,
          "aria-current": String(item.id === conversation),
          onclick: () => openConversation(item.id),
        }, item.title),
        el("button", {
          type: "button",
          "aria-label": `Delete the conversation ${item.title}`,
          onclick: () => deleteConversation(item.id),
        }, "Delete"))),
  );
}

function clearMessages() {
  $("messages").replaceChildren($("welcome"));
  $("welcome").hidden = false;
}

async function openConversation(id) {
  if (busy) return;
  const messages = await request(`/conversations/${id}`);
  conversation = id;
  clearMessages();
  for (const message of messages) {
    show(message.role === "user" ? el("div", { className: "question" }, message.content) : renderAnswer(message.details));
  }
  await loadConversations();
}

async function newConversation() {
  conversation = null;
  clearMessages();
  await loadConversations();
  $("question").focus();
}

async function deleteConversation(id) {
  if (busy) return;
  await request(`/conversations/${id}`, { method: "DELETE" });
  if (id === conversation) await newConversation();
  else await loadConversations();
}

$("new").addEventListener("click", newConversation);

Promise.all([loadDocuments(), loadConversations()]).catch((error) => {
  $("engine").textContent = error.message;
});
