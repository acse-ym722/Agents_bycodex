const state = {
  providers: {},
  defaults: {},
  agents: {},
};

const byId = (id) => document.getElementById(id);

function makeSessionId() {
  return `session-${new Date().toISOString().replace(/[:.]/g, "-")}`;
}

function currentUserId() {
  return byId("userIdInput").value.trim() || "default-user";
}

function currentSessionId() {
  return byId("sessionIdInput").value.trim() || "default";
}

function logEvent(message) {
  const entry = document.createElement("div");
  entry.className = "log-item";
  entry.textContent = `${new Date().toLocaleTimeString()}  ${message}`;
  byId("eventLog").prepend(entry);
}

function setHealth(ok) {
  const badge = byId("healthBadge");
  badge.textContent = ok ? "Online" : "Offline";
  badge.className = `pill ${ok ? "pill-ok" : "pill-warn"}`;
  byId("healthText").textContent = ok ? "FastAPI runtime ready" : "API not reachable";
}

function setOutput(id, value) {
  byId(id).textContent = typeof value === "string" ? value : JSON.stringify(value, null, 2);
}

function createMessageNode(role, content, meta = "") {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;

  const metaDiv = document.createElement("div");
  metaDiv.className = "message-meta";
  metaDiv.textContent = meta || role;

  const body = document.createElement("div");
  body.className = "message-body";
  body.textContent = content;

  wrapper.append(metaDiv, body);
  return { wrapper, body };
}

function renderTranscript(history) {
  const transcript = byId("chatTranscript");
  transcript.innerHTML = "";
  if (!history.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No conversation history for this session yet.";
    transcript.append(empty);
    return;
  }
  history.forEach((turn) => {
    const node = createMessageNode(turn.role, turn.content, `${turn.role} · ${turn.channel || "chat"}`);
    transcript.append(node.wrapper);
  });
  transcript.scrollTop = transcript.scrollHeight;
}

function renderHistory(history) {
  const list = byId("historyList");
  list.innerHTML = "";
  if (!history.length) {
    list.innerHTML = '<div class="empty-state">No stored turns yet.</div>';
    return;
  }
  history
    .slice()
    .reverse()
    .forEach((turn) => {
      const item = document.createElement("div");
      item.className = "history-item";
      item.innerHTML = `
        <div class="history-role">${turn.role} · ${turn.channel || "chat"}</div>
        <div>${escapeHtml(turn.content.slice(0, 180))}</div>
      `;
      list.append(item);
    });
}

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderProfile(snapshot) {
  const summary = snapshot.summary || "No durable user profile facts captured yet.";
  byId("profileSummary").textContent = summary;

  const graph = byId("profileGraph");
  graph.innerHTML = "";
  const center = document.createElement("div");
  center.className = "profile-center";
  center.textContent = snapshot.user_id;
  graph.append(center);

  const triples = snapshot.triples || [];
  if (!triples.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "The profile graph will grow as the user reveals preferences and goals.";
    graph.append(empty);
    return;
  }

  triples.slice(-10).forEach((triple) => {
    const edge = document.createElement("div");
    edge.className = "profile-edge";
    edge.innerHTML = `
      <div class="edge-relation">${escapeHtml(triple.relation || "")}</div>
      <div>${escapeHtml(triple.object || "")}</div>
    `;
    graph.append(edge);
  });
}

function fillSelect(id, items, preferred) {
  const select = byId(id);
  select.innerHTML = "";
  items.forEach((item) => {
    const option = document.createElement("option");
    option.value = item;
    option.textContent = item;
    if (item === preferred) option.selected = true;
    select.append(option);
  });
}

function preferredProvider(items, fallback) {
  if (items.includes("poe_small")) return "poe_small";
  return fallback;
}

function providerNames(types) {
  return Object.entries(state.providers)
    .filter(([, config]) => types.includes(config.type))
    .map(([name]) => name);
}

async function apiGet(path) {
  const response = await fetch(path);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || `${path} failed`);
  return data;
}

async function apiPost(path, payload) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || `${path} failed`);
  return data;
}

async function streamPost(path, payload, handlers) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok || !response.body) {
    const text = await response.text();
    throw new Error(text || `${path} failed`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop() || "";
    for (const eventBlock of events) {
      const lines = eventBlock.split("\n");
      let eventName = "message";
      let dataLine = "";
      lines.forEach((line) => {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        if (line.startsWith("data:")) dataLine += line.slice(5).trim();
      });
      if (!dataLine) continue;
      const payloadData = JSON.parse(dataLine);
      if (handlers.onEvent) handlers.onEvent(eventName, payloadData);
      if (eventName === "chunk" && handlers.onChunk) handlers.onChunk(payloadData);
      if (eventName === "status" && handlers.onStatus) handlers.onStatus(payloadData);
      if (eventName === "step_start" && handlers.onStepStart) handlers.onStepStart(payloadData);
      if (eventName === "step_delta" && handlers.onStepDelta) handlers.onStepDelta(payloadData);
      if (eventName === "step_done" && handlers.onStepDone) handlers.onStepDone(payloadData);
      if (eventName === "done" && handlers.onDone) handlers.onDone(payloadData);
      if (eventName === "error" && handlers.onError) handlers.onError(payloadData);
    }
  }
}

function chatPayload() {
  const systemPrompt = byId("chatSystemPrompt").value.trim();
  const userPrompt = byId("chatUserPrompt").value.trim();
  const messages = [];
  if (systemPrompt) messages.push({ role: "system", content: systemPrompt });
  messages.push({ role: "user", content: userPrompt });
  return {
    provider: byId("chatProvider").value,
    messages,
    temperature: Number(byId("chatTemperature").value || 0.2),
    max_new_tokens: Number(byId("chatMaxTokens").value || 256),
    user_id: currentUserId(),
    session_id: currentSessionId(),
    include_profile: byId("chatIncludeProfile").checked,
  };
}

async function loadRuntime() {
  const [health, providers, agents] = await Promise.all([
    apiGet("/health"),
    apiGet("/providers"),
    apiGet("/agents"),
  ]);
  state.providers = providers.providers;
  state.defaults = providers.defaults;
  state.agents = agents;

  setHealth(health.status === "ok");
  byId("defaultLlm").textContent = state.defaults.llm || "-";
  byId("defaultEmbedding").textContent = state.defaults.embedding || "-";
  byId("providerCount").textContent = String(Object.keys(state.providers).length);
  byId("agentCount").textContent = String(Object.keys(state.agents).length);

  const llmProviders = providerNames(["poe", "openai_compatible", "local_transformers"]);
  const embeddingProviders = providerNames(["local_embedding"]);
  const fastRemotePreferred = preferredProvider(llmProviders, state.defaults.llm);

  fillSelect("chatProvider", llmProviders, state.defaults.llm);
  fillSelect("workflowProvider", llmProviders, fastRemotePreferred);
  fillSelect("ragProvider", llmProviders, state.defaults.llm);
  fillSelect("kgProvider", llmProviders, state.defaults.llm);
  fillSelect("workflowEmbeddingProvider", embeddingProviders, state.defaults.embedding);
  fillSelect("embeddingProvider", embeddingProviders, state.defaults.embedding);
  logEvent("Runtime metadata refreshed");
}

async function refreshProfileAndHistory() {
  const userId = encodeURIComponent(currentUserId());
  const sessionId = encodeURIComponent(currentSessionId());
  const [profile, history] = await Promise.all([
    apiGet(`/users/${userId}/profile?session_id=${sessionId}`),
    apiGet(`/users/${userId}/history?session_id=${sessionId}&limit=40`),
  ]);
  renderProfile(profile);
  renderHistory(history.history || []);
  renderTranscript(history.history || []);
  logEvent("User profile and session history loaded");
}

async function handleChatSend() {
  const userPrompt = byId("chatUserPrompt").value.trim();
  if (!userPrompt) return;

  const payload = chatPayload();
  const transcript = byId("chatTranscript");
  if (transcript.querySelector(".empty-state")) transcript.innerHTML = "";

  const userNode = createMessageNode("user", userPrompt, `user · ${currentSessionId()}`);
  transcript.append(userNode.wrapper);
  const assistantNode = createMessageNode("assistant", "", `assistant · ${payload.provider}`);
  transcript.append(assistantNode.wrapper);
  transcript.scrollTop = transcript.scrollHeight;
  byId("chatUserPrompt").value = "";

  let fullText = "";
  await streamPost("/chat/stream", payload, {
    onChunk: ({ delta }) => {
      fullText += delta;
      assistantNode.body.textContent = fullText;
      transcript.scrollTop = transcript.scrollHeight;
    },
    onDone: () => {
      logEvent(`Streaming chat completed with ${payload.provider}`);
    },
    onError: ({ detail }) => {
      throw new Error(detail);
    },
  });
  await refreshProfileAndHistory();
}

async function handleWorkflow() {
  const payload = {
    task: byId("workflowTask").value.trim(),
    provider: byId("workflowProvider").value,
    embedding_provider: byId("workflowEmbeddingProvider").value,
    user_id: currentUserId(),
    session_id: currentSessionId(),
    include_profile: byId("workflowIncludeProfile").checked,
    use_rag: byId("workflowUseRag").checked,
    entity: byId("workflowEntity").value.trim(),
    top_k: 4,
    temperature: Number(byId("workflowTemperature").value || 0.2),
    max_new_tokens: Number(byId("workflowMaxTokens").value || 768),
  };

  byId("workflowPlanner").textContent = "Running planner...";
  byId("workflowResearcher").textContent = "Waiting for planner...";
  byId("workflowCritic").textContent = "Waiting for researcher...";
  byId("workflowExecutor").textContent = "Waiting for critic...";
  setOutput("workflowFinal", "Workflow is running...");

  logEvent(
    `Workflow started with ${payload.provider}, RAG=${payload.use_rag}, profile=${payload.include_profile}, max_tokens=${payload.max_new_tokens}`,
  );

  await streamPost("/workflow/stream", payload, {
    onStatus: ({ stage }) => {
      logEvent(`Workflow status: ${stage}`);
    },
    onStepStart: ({ step }) => {
      if (!step || !step.name) return;
      if (step.name === "planner") byId("workflowPlanner").textContent = "";
      if (step.name === "researcher") byId("workflowResearcher").textContent = "";
      if (step.name === "critic") byId("workflowCritic").textContent = "";
      if (step.name === "executor") byId("workflowExecutor").textContent = "";
      logEvent(`Workflow step started: ${step.title || step.name}`);
    },
    onStepDelta: ({ step }) => {
      if (!step || !step.name) return;
      if (step.name === "planner") byId("workflowPlanner").textContent = step.output || "";
      if (step.name === "researcher") byId("workflowResearcher").textContent = step.output || "";
      if (step.name === "critic") byId("workflowCritic").textContent = step.output || "";
      if (step.name === "executor") byId("workflowExecutor").textContent = step.output || "";
    },
    onStepDone: ({ step }) => {
      if (!step || !step.name) return;
      logEvent(`Workflow step completed: ${step.title || step.name}`);
    },
    onDone: async ({ result }) => {
      setOutput("workflowFinal", result?.final_answer || "");
      logEvent("Workflow run completed");
      await refreshProfileAndHistory();
    },
    onError: ({ detail }) => {
      throw new Error(detail);
    },
  });
}

async function handleRagIndex() {
  const result = await apiPost("/rag/index", {
    directory: byId("ragDirectory").value.trim(),
    extensions: [".md", ".txt", ".py", ".json", ".csv"],
  });
  setOutput("ragOutput", result);
  logEvent(`RAG indexed ${result.indexed_chunks} chunks`);
}

async function handleRagQuery() {
  const result = await apiPost("/rag/query", {
    question: byId("ragQuestion").value.trim(),
    provider: byId("ragProvider").value,
    embedding_provider: byId("embeddingProvider").value,
    top_k: 4,
    user_id: currentUserId(),
    session_id: currentSessionId(),
    include_profile: true,
  });
  setOutput("ragOutput", result);
  logEvent("RAG query completed");
  await refreshProfileAndHistory();
}

function parseTriples(raw) {
  return raw
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const [subject, relation, object] = line.split("|").map((part) => part.trim());
      return { subject, relation, object, source: "ui" };
    });
}

async function handleKgAdd() {
  const result = await apiPost("/kg/triples", { triples: parseTriples(byId("kgTriples").value) });
  setOutput("kgOutput", result);
  logEvent(`KG added ${result.triples.length} triples`);
}

async function handleKgExtract() {
  const result = await apiPost("/kg/extract", {
    text: byId("kgExtractText").value,
    provider: byId("kgProvider").value,
    source: "ui",
  });
  setOutput("kgOutput", result);
  logEvent(`KG extracted ${result.triples.length} triples`);
}

async function handleKgQuery() {
  const entity = encodeURIComponent(byId("kgEntity").value.trim());
  const result = await apiGet(`/kg/query?entity=${entity}`);
  setOutput("kgOutput", result);
  logEvent(`KG query completed for ${decodeURIComponent(entity)}`);
}

function bindQuickPrompts() {
  document.querySelectorAll(".quick-button").forEach((button) => {
    button.addEventListener("click", () => {
      byId("chatUserPrompt").value = button.dataset.prompt || "";
    });
  });
}

function registerEvents() {
  byId("refreshRuntimeButton").addEventListener("click", () => runAction(loadRuntime, "Runtime refresh failed"));
  byId("refreshProfileButton").addEventListener("click", () => runAction(refreshProfileAndHistory, "Profile refresh failed"));
  byId("newSessionButton").addEventListener("click", () => {
    byId("sessionIdInput").value = makeSessionId();
    logEvent("New session created");
    runAction(refreshProfileAndHistory, "History refresh failed");
  });
  byId("clearLogButton").addEventListener("click", () => {
    byId("eventLog").innerHTML = "";
  });
  byId("chatSendButton").addEventListener("click", () => runAction(handleChatSend, "Streaming chat failed"));
  byId("chatReloadButton").addEventListener("click", () => runAction(refreshProfileAndHistory, "History reload failed"));
  byId("workflowRunButton").addEventListener("click", () => runAction(handleWorkflow, "Workflow run failed"));
  byId("ragIndexButton").addEventListener("click", () => runAction(handleRagIndex, "RAG indexing failed"));
  byId("ragQueryButton").addEventListener("click", () => runAction(handleRagQuery, "RAG query failed"));
  byId("kgAddButton").addEventListener("click", () => runAction(handleKgAdd, "KG add failed"));
  byId("kgExtractButton").addEventListener("click", () => runAction(handleKgExtract, "KG extraction failed"));
  byId("kgQueryButton").addEventListener("click", () => runAction(handleKgQuery, "KG query failed"));
}

async function runAction(action, failureMessage) {
  try {
    await action();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    logEvent(`${failureMessage}: ${message}`);
    alert(`${failureMessage}\n${message}`);
  }
}

async function init() {
  byId("sessionIdInput").value = makeSessionId();
  registerEvents();
  bindQuickPrompts();
  await runAction(loadRuntime, "Initial runtime load failed");
  await runAction(refreshProfileAndHistory, "Initial profile load failed");
}

window.addEventListener("DOMContentLoaded", init);
