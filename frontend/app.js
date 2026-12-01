const dialog = document.querySelector("dialog");
dialog.querySelector("button").onclick = () => dialog.close();

function node(tag, text, classes) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (classes) element.className = classes;
  return element;
}

function citations(items) {
  const row = node("div", undefined, "citations");
  for (const item of items ?? []) {
    const button = node("button", `p. ${item.page} · ${item.chunk_id}`, "citation");
    button.type = "button";
    button.onclick = () => {
      dialog.querySelector("h2").textContent = `Curriculum page ${item.page}`;
      dialog.querySelector("img").src = `/documents/${encodeURIComponent(item.document_id)}/pages/${item.page}`;
      dialog.showModal();
    };
    row.append(button);
  }
  return row;
}

async function request(path, payload) {
  const response = await fetch(path, payload && {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
  });
  const data = await response.json();
  if (!response.ok) throw Error(typeof data.detail === "string" ? data.detail : "Please check your input.");
  return data;
}

function claimCard(claim) {
  const card = node("article");
  card.append(node("h3", claim.text || claim.status), node("p", `${claim.status} · ${claim.method}`, "meta"),
    node("p", claim.reason), citations(claim.citations));
  if (claim.conflicts?.length) {
    card.append(node("h4", "Conflicting sources"));
    for (const fact of claim.conflict_observations ?? []) {
      card.append(node("p", `p. ${fact.source_page} · ${fact.raw_value}`, "meta"));
    }
    card.append(citations(claim.conflicts));
  }
  return card;
}

function renderAsk(data, output) {
  const card = node("article");
  card.append(node("h2", data.status), node("p", data.answer, "answer"),
    node("p", `${data.timing_ms.total} ms`, "meta"), citations(data.citations));
  output.append(card);
  for (const claim of data.claims) output.append(claimCard(claim));
}

function renderCompare(data, output) {
  for (const [mode, result] of Object.entries(data)) {
    const section = node("article");
    section.append(node("h2", mode.replaceAll("_", " ")));
    if (result.error) section.append(node("p", result.error));
    else {
      section.append(node("p", `${result.timing_ms.total} ms`, "meta"));
      for (const hit of result.results) {
        const card = node("article");
        const evidence = hit.evidence;
        const scores = Object.entries(hit.scores).filter(([, v]) => v !== null)
          .map(([key, value]) => `${key} ${value.toFixed(3)}`).join(" · ");
        card.append(node("p", `#${hit.rank} · ${scores}`, "meta"),
          node("p", evidence.text.slice(0, 360)),
          citations([...new Set(evidence.source_refs.map(ref => ref.page))]
            .map(page => ({page, document_id: evidence.document_id, chunk_id: hit.chunk_id}))));
        section.append(card);
      }
    }
    output.append(section);
  }
}

function renderEvaluation(data, output) {
  if (data.status === "no_run") {
    output.append(node("p", "No evaluation run has been saved."));
    return;
  }
  for (const [experiment, groups] of Object.entries(data.metrics)) {
    const card = node("article");
    const table = node("table");
    for (const [group, values] of Object.entries(groups)) {
      const row = node("tr");
      row.append(node("th", group), node("td", Object.entries(values)
        .filter(([, value]) => typeof value === "number")
        .map(([metric, value]) => `${metric} ${Number(value.toFixed(4))}`).join(" · ")));
      table.append(row);
    }
    card.append(node("h2", experiment), table);
    output.append(card);
  }
  if (data.failures?.length) {
    const card = node("article");
    card.append(node("h2", "Failure cases"));
    for (const failure of data.failures.slice(0, 30)) card.append(node("p", `${failure.id} · ${failure.reason}`));
    output.append(card);
  }
}

async function handle(path, payload, output, render, button) {
  if (button) button.disabled = true;
  output.replaceChildren(node("p", "Working…"));
  try {
    const data = await request(path, payload);
    output.replaceChildren();
    render(data, output);
  } catch (error) {
    output.replaceChildren(node("p", error.message));
  } finally {
    if (button) button.disabled = false;
  }
}

for (const button of document.querySelectorAll("nav button")) {
  button.onclick = () => {
    for (const tab of document.querySelectorAll("nav button")) tab.setAttribute("aria-pressed", tab === button);
    for (const panel of document.querySelectorAll("main > section")) panel.hidden = panel.id !== button.dataset.panel;
    if (button.dataset.panel === "evaluation") handle("/evaluation/results", null,
      document.querySelector("#evaluation .output"), renderEvaluation);
  };
}

const endpoints = {ask: ["/ask", renderAsk], retrieve: ["/compare", renderCompare],
  verify: ["/verify", (data, output) => output.append(claimCard(data))]};
for (const [id, [path, render]] of Object.entries(endpoints)) {
  const panel = document.getElementById(id);
  const form = panel.querySelector("form");
  form.onsubmit = event => {
    event.preventDefault();
    const payload = Object.fromEntries(new FormData(form));
    if (payload.language === "") delete payload.language;
    if ("evidence_ids" in payload) {
      const ids = payload.evidence_ids.split(",").map(id => id.trim()).filter(Boolean);
      if (ids.length) payload.evidence_ids = ids;
      else delete payload.evidence_ids;
    }
    handle(path, payload, panel.querySelector(".output"), render, form.querySelector("button"));
  };
}
