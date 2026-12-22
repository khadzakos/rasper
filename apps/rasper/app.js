const cards = [];
const launch = document.querySelector("#launch");
const runControls = document.querySelector("#run-controls");
const epochsInput = document.querySelector("#epochs");
const runMode = document.querySelector("#run-mode");
const saveCheckpoint = document.querySelector("#save-checkpoint");
const chooseCheckpoint = document.querySelector("#choose-checkpoint");
const checkpointFile = document.querySelector("#checkpoint-file");
const checkpointSelection = document.querySelector("#checkpoint-selection");
const checkpointName = document.querySelector("#checkpoint-name");
const clearCheckpoint = document.querySelector("#clear-checkpoint");
const graphOnly = document.body.dataset.view === "graph";
const sampleApi = `/api/samples/${encodeURIComponent(document.body.dataset.sample)}`;
const runState = document.querySelector(graphOnly ? "#graph-run-state" : "#run-state");
const stageLog = document.querySelector("#stage-log");
const error = document.querySelector("#request-error");
const labels = {
  idle: "Ожидает", running: "Выполняется", success: "Завершено",
  failed: "Ошибка", stopped: "Остановлено",
};

let current = null;
let active = 0;
let starting = false;
let revision = 0;
let displayedRun = null;

function showError(message) {
  error.textContent = message;
  error.hidden = !message;
}

function mountGraph(spec) {
  document.querySelector("#experiment-title").textContent = spec.title;
  const stageTemplate = document.querySelector("#stage-template");
  const linkTemplate = document.querySelector("#link-template");
  const columns = [];
  spec.stages.forEach((stage, index) => {
    const template = stageTemplate.content.firstElementChild;
    const card = graphOnly ? document.createElement("div") : template.cloneNode(true);
    if (graphOnly) {
      card.className = "stage";
      card.append(template.firstElementChild.cloneNode(true));
    }
    const [stageId, worker] = card.querySelectorAll(".stage-id span");
    stageId.textContent = `СТАДИЯ ${index + 1}`;
    worker.textContent = stage.worker;
    card.querySelector(".stage-name").textContent = stage.title;
    card.querySelector(".stage-description").textContent = stage.description;
    if (!graphOnly) {
      card.addEventListener("click", () => {
        active = index;
        render();
        stageLog.scrollTop = stageLog.scrollHeight;
      });
    }
    cards.push(card);
    graph.append(card);
    columns.push("minmax(0, 1fr)");

    const link = spec.links[index];
    if (link) {
      const edges = linkTemplate.content.firstElementChild.cloneNode(true);
      edges.querySelector(".forward .edge-label").textContent = link.forward;
      edges.querySelector(".backward .edge-label").textContent = link.backward;
      edges.setAttribute("aria-label", `${link.forward} вперёд, ${link.backward} назад`);
      graph.append(edges);
      columns.push("clamp(115px, 16vw, 212px)");
    }
  });
  graph.style.setProperty("--columns", columns.join(" "));
}

function renderRunControls() {
  const running = current?.state === "running";
  const busy = starting || running;
  launch.disabled = epochsInput.disabled = busy;
  runMode.disabled = busy || (current !== null && current.mode === undefined);
  chooseCheckpoint.disabled = clearCheckpoint.disabled = busy;
  const file = checkpointFile.files[0];
  checkpointSelection.hidden = !file;
  checkpointName.textContent = file?.name ?? "";
  launch.firstChild.textContent = file ? "Дообучить " : "Запустить ";
  saveCheckpoint.hidden = !current?.checkpoint;
}

chooseCheckpoint.addEventListener("click", () => checkpointFile.click());
checkpointFile.addEventListener("change", renderRunControls);
clearCheckpoint.addEventListener("click", () => {
  checkpointFile.value = "";
  renderRunControls();
});
saveCheckpoint.href = `${sampleApi}/checkpoint`;

function renderBatchPlan() {
  if (!current) return;
  const mode = current.mode === undefined ? "quick"
    : current.state === "running" ? current.mode : runMode.value;
  const summary = mode === "quick" ? (current.graph.quickSummary ?? current.graph.summary) : "Вся обучающая и тестовая выборки";
  document.querySelector("#batch-plan").textContent = summary;
}

runMode.addEventListener("change", renderBatchPlan);

function render() {
  if (!current) return;
  if (!cards.length) mountGraph(current.graph);
  const { state, stages, log } = current;
  runState.dataset.state = state;
  runState.textContent = { idle: "Готов к запуску", running: "Прогон выполняется",
    success: "Прогон завершён", failed: "Прогон завершился с ошибкой" }[state];
  renderRunControls();
  if (current.run && current.run !== displayedRun) {
    displayedRun = current.run;
    epochsInput.value = current.epochs;
    runMode.value = current.mode ?? "quick";
  }
  renderBatchPlan();

  cards.forEach((card, index) => {
    const stage = stages[index];
    const percent = stage.total ? Math.round(100 * stage.completed / stage.total) : 0;
    card.style.setProperty("--fill", `${percent}%`);
    card.dataset.state = stage.state;
    if (!graphOnly) card.setAttribute("aria-pressed", index === active);
    card.querySelector(".stage-state").textContent = labels[stage.state];
    card.querySelector(".stage-progress strong").textContent = `${percent}%`;
  });

  if (graphOnly) return;
  updateMetricCharts(current.metrics ?? []);
  const selected = stages[active];
  document.querySelector("#log-title").textContent = `Логи стадии ${active + 1}`;
  document.querySelector("#stage-message").textContent = selected.message;
  document.querySelector("#batch-count").textContent =
    selected.total ? `${selected.completed} / ${selected.total} батчей` : "";
  const content = selected.logs.join("\n") || "Здесь появятся логи после запуска.";
  if (stageLog.textContent !== content) {
    const following = stageLog.scrollHeight - stageLog.scrollTop - stageLog.clientHeight < 16;
    stageLog.textContent = content;
    if (following) stageLog.scrollTop = stageLog.scrollHeight;
  }
  document.querySelector("#run-output").hidden = !log.length;
  document.querySelector("#run-log").textContent = log.join("\n");
}

runControls.addEventListener("submit", async event => {
  event.preventDefault();
  const epochs = epochsInput.valueAsNumber;
  const mode = runMode.value;
  const file = checkpointFile.files[0];
  starting = true;
  renderRunControls();
  revision++;
  showError("");
  try {
    const response = await fetch(`${sampleApi}/${file ? "resume" : "run"}`, {
      method: "POST",
      headers: file ? { "Content-Type": "application/octet-stream", "X-Rasper-Epochs": String(epochs), "X-Rasper-Mode": mode }
        : { "Content-Type": "application/json" },
      body: file ?? JSON.stringify({ epochs, mode }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    current = data;
    checkpointFile.value = "";
  } catch (err) {
    showError(err.message || "Не удалось запустить прогон");
  } finally {
    starting = false;
    renderRunControls();
    render();
  }
});

async function poll() {
  const request = revision;
  try {
    if (!starting) {
      const response = await fetch(`${sampleApi}/${graphOnly ? "graph" : "status"}`);
      if (!response.ok) throw new Error();
      const status = await response.json();
      if (request === revision && !starting) {
        current = status;
        render();
      }
    }
  } catch {
    runState.textContent = "Нет связи с панелью";
  } finally {
    setTimeout(poll, 350);
  }
}

const viewport = document.querySelector(".graph-viewport");
const canvas = document.querySelector(".graph-canvas");
const graph = document.querySelector(".graph");
const zoomOut = document.querySelector("#zoom-out");
const zoomIn = document.querySelector("#zoom-in");
const zoomReset = document.querySelector("#zoom-reset");
const minZoom = 0.5;
const maxZoom = 2;
let zoom = 1;

function sizeGraph() {
  const width = viewport.clientWidth;
  graph.style.width = `${width}px`;
  graph.style.transform = `scale(${zoom})`;
  canvas.style.width = `${Math.ceil(width * zoom)}px`;
  canvas.style.height = `${Math.ceil(graph.offsetHeight * zoom)}px`;
}

function setZoom(requested, pointer) {
  const next = Math.min(maxZoom, Math.max(minZoom, requested));
  if (next === zoom) return;

  const frame = viewport.getBoundingClientRect();
  const before = canvas.getBoundingClientRect();
  const x = pointer?.clientX ?? frame.left + viewport.clientWidth / 2;
  const y = pointer?.clientY ?? frame.top + viewport.clientHeight / 2;
  const graphX = (x - before.left) / zoom;
  const graphY = (y - before.top) / zoom;

  zoom = next;
  zoomReset.textContent = `${Math.round(zoom * 100)}%`;
  zoomReset.setAttribute("aria-label", `Сбросить масштаб, сейчас ${zoomReset.textContent}`);
  zoomOut.disabled = zoom <= minZoom;
  zoomIn.disabled = zoom >= maxZoom;
  sizeGraph();

  const after = canvas.getBoundingClientRect();
  viewport.scrollLeft += after.left + graphX * zoom - x;
  viewport.scrollTop += after.top + graphY * zoom - y;
}

zoomOut.addEventListener("click", () => setZoom(zoom - 0.25));
zoomIn.addEventListener("click", () => setZoom(zoom + 0.25));
zoomReset.addEventListener("click", () => setZoom(1));

let gestureZoom = null;
viewport.addEventListener("wheel", event => {
  // Chromium sends trackpad pinches as Ctrl+wheel. Plain scrolling pans the graph.
  if (!event.ctrlKey || !event.cancelable) return;
  event.preventDefault();
  if (gestureZoom !== null) return;
  const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewport.clientHeight : 1;
  setZoom(zoom * Math.exp(-event.deltaY * unit * 0.008), event);
}, { passive: false });

// Safari exposes trackpad pinch through its gesture events.
viewport.addEventListener("gesturestart", event => {
  event.preventDefault();
  gestureZoom = zoom;
}, { passive: false });
viewport.addEventListener("gesturechange", event => {
  if (gestureZoom === null) return;
  event.preventDefault();
  setZoom(gestureZoom * event.scale, event);
}, { passive: false });
viewport.addEventListener("gestureend", event => {
  if (gestureZoom === null) return;
  event.preventDefault();
  gestureZoom = null;
}, { passive: false });

const graphObserver = new ResizeObserver(sizeGraph);
graphObserver.observe(viewport);
graphObserver.observe(graph);

document.querySelector("#open-graph").addEventListener("click", event => {
  const link = event.currentTarget;
  const features = `popup,width=${screen.availWidth},height=${screen.availHeight},left=0,top=0`;
  const popup = window.open(link.href, link.target, features);
  if (popup) {
    event.preventDefault();
    popup.focus();
  }
});

if (graphOnly) {
  const actions = document.querySelector("#graph-actions");
  actions.prepend(runControls);
  actions.hidden = false;
  document.querySelector(".execution-heading").after(error);

  document.querySelector("#exit-graph").addEventListener("click", event => {
    if (!window.opener || window.opener.closed) return;
    event.preventDefault();
    const dashboard = event.currentTarget.href;
    window.opener.focus();
    window.close();
    // Some browsers open named windows as tabs and refuse to close them.
    setTimeout(() => {
      if (!window.closed) window.location.assign(dashboard);
    }, 0);
  });
}

sizeGraph();
poll();
