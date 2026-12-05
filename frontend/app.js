const dialog = document.querySelector("dialog");
dialog.querySelector("button").onclick = () => dialog.close();

function node(tag, text, classes) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (classes) element.className = classes;
  return element;
}

const collection = document.querySelector("#collection");

function locatorLabel(locator) {
  if (locator.kind === "pdf") return `Page ${locator.page}`;
  if (locator.kind === "docx") return locator.row ? `Block ${locator.block}, row ${locator.row}` : `Paragraph ${locator.paragraph}`;
  return `Lines ${locator.start}–${locator.end}`;
}

function citations(items) {
  const row = node("div", undefined, "citations");
  const collectionId = collection.value;
  for (const item of items ?? []) {
    const button = node("button", locatorLabel(item.locator), "citation");
    button.type = "button";
    button.onclick = async () => {
      const params = new URLSearchParams({collection_id: collectionId, version: item.version, chunk_id: item.chunk_id});
      const path = `/documents/${encodeURIComponent(item.document_id)}`;
      const raw = dialog.querySelector("pre");
      const image = dialog.querySelector("img");
      image.hidden = true;
      dialog.querySelector("h2").textContent = locatorLabel(item.locator);
      raw.textContent = "Loading…";
      dialog.showModal();
      try {
        const data = await request(`${path}/source?${params}`);
        raw.textContent = data.raw_text;
        if (item.locator.kind === "pdf") {
          image.src = `${path}/pages/${item.locator.page}?${params}`;
          image.hidden = false;
        }
      } catch (error) {
        raw.textContent = error.message;
      }
    };
    row.append(button);
  }
  return row;
}

async function request(path, payload) {
  const response = await fetch(path, payload instanceof FormData ? {method: "POST", body: payload}
    : typeof payload === "string" ? {method: payload}
    : payload ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)} : undefined);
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
    for (const passage of claim.conflict_passages ?? []) {
      card.append(node("blockquote", passage.excerpt), citations([passage.citation]));
    }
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
    node("p", `${data.provider} · ${data.model ?? ""} · ${data.timing_ms.total} ms`, "meta"), citations(data.citations));
  for (const warning of data.warnings ?? []) card.append(node("p", warning));
  output.append(card);
  if (data.evidence_experiment?.validated.length) {
    const records = node("details");
    records.append(node("summary", "Validated evidence records"));
    for (const item of data.evidence_experiment.validated) {
      records.append(node("p", item.assertion), node("blockquote", item.quote),
        node("p", `${item.id} · ${item.source_id} · characters ${item.start}–${item.end}`, "meta"));
    }
    output.append(records);
  }
  if (data.unresolved_claims?.length) {
    const review = node("article");
    review.append(node("h2", "Unresolved claims for review"));
    for (const item of data.unresolved_claims) {
      review.append(node("p", item.text), node("p", item.reason, "meta"), citations(item.review_sources));
    }
    output.append(review);
  }
  for (const claim of data.claims) output.append(claimCard(claim));
}

function renderCompare(data, output) {
  for (const [mode, result] of Object.entries(data)) {
    const section = node("article");
    section.append(node("h2", mode.replaceAll("_", " ")));
    if (result.error) section.append(node("p", result.error));
    else {
      section.append(node("p", `${result.timing_ms.total} ms`, "meta"), node("p", result.original_query));
      if (result.variants?.length > 1) section.append(node("p", result.variants.join(" / "), "meta"));
      if (result.warning) section.append(node("p", result.warning));
      for (const hit of result.results) {
        const card = node("article");
        const evidence = hit.evidence;
        const scores = Object.entries(hit.scores).filter(([, v]) => v !== null)
          .map(([key, value]) => `${key} ${value.toFixed(3)}`).join(" · ");
        card.append(node("p", `#${hit.rank} · ${scores}`, "meta"),
          node("p", evidence.text.slice(0, 360)),
          citations([{locator: evidence.source_locator, document_id: evidence.document_id, version: evidence.document_version, chunk_id: hit.chunk_id}]));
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
    if (payload?.collection_id && payload.collection_id !== collection.value) return;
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
    payload.collection_id = collection.value;
    if ("evidence_ids" in payload) {
      const ids = payload.evidence_ids.split(",").map(id => id.trim()).filter(Boolean);
      if (ids.length) payload.evidence_ids = ids;
      else delete payload.evidence_ids;
    }
    handle(path, payload, panel.querySelector(".output"), render, form.querySelector("button"));
  };
}


const knowledge = document.querySelector("#knowledge .output");
const collectionError = error => knowledge.replaceChildren(node("p", error.message));

async function listDocuments() {
  const cid = collection.value;
  if (!cid) {
    knowledge.replaceChildren(node("p", "Create a collection to upload documents."));
    return;
  }
  const params = new URLSearchParams({collection_id: cid});
  const documents = await request(`/documents?${params}`);
  if (cid !== collection.value) return;
  knowledge.replaceChildren();
  for (const doc of documents) {
    const card = node("article");
    const path = `/documents/${encodeURIComponent(doc.document_id)}`;
    card.append(node("h3", doc.filename), node("p", `${doc.ingestion_status} · ${doc.language} · Version ${doc.version}`));
    for (const warning of doc.warnings) card.append(node("p", warning));
    for (const [label, suffix, method] of [["Reindex", "/reindex", "POST"], ["Delete", "", "DELETE"]]) {
      const button = node("button", label);
      button.onclick = async () => {
        if (method === "DELETE" && !window.confirm(`Delete ${doc.filename}?`)) return;
        button.disabled = true;
        try {
          await request(`${path}${suffix}?${params}`, method);
          await listDocuments();
        } catch (error) {
          collectionError(error);
        }
      };
      card.append(button);
    }
    knowledge.append(card);
  }
}

async function reloadCollections(selected) {
  const groups = await request("/collections");
  collection.replaceChildren(...groups.map(item => new Option(item.name, item.collection_id)));
  if (selected) collection.value = selected;
  await listDocuments();
}

collection.onchange = () => {
  for (const output of document.querySelectorAll("#ask .output, #retrieve .output, #verify .output")) output.replaceChildren();
  listDocuments().catch(collectionError);
};
document.querySelector("#create").onsubmit = async event => {
  event.preventDefault();
  try {
    const created = await request("/collections", Object.fromEntries(new FormData(event.target)));
    await reloadCollections(created.collection_id);
    event.target.reset();
  } catch (error) {
    collectionError(error);
  }
};
document.querySelector("#upload").onsubmit = async event => {
  event.preventDefault();
  if (!collection.value) return collectionError(Error("Select a collection."));
  const form = event.target;
  const button = form.querySelector("button");
  button.disabled = true;
  const payload = new FormData(form);
  payload.set("collection_id", collection.value);
  try {
    await request("/documents", payload);
    form.reset();
    await listDocuments();
  } catch (error) {
    collectionError(error);
  } finally {
    button.disabled = false;
  }
};
reloadCollections().catch(collectionError);
request("/health").then(data => {
  document.querySelector("#provider-status").textContent = data.provider_error ||
    (data.readiness.generation ? `Generation · ${data.provider_mode}` : "Generation unavailable");
}).catch(() => {
  document.querySelector("#provider-status").textContent = "Service readiness unavailable";
});
