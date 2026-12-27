"use strict";

const state = {
  model: null,
  metadata: null,
  inputElements: {},
};

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatNumber(value) {
  if (Math.abs(value) >= 100) {
    return value.toFixed(0);
  }
  if (Math.abs(value) >= 10) {
    return value.toFixed(1);
  }
  return value.toFixed(2);
}

function riskTier(probability, metadata) {
  if (probability >= metadata.risk_high) {
    return "High";
  }
  if (probability >= metadata.risk_moderate) {
    return "Moderate";
  }
  return "Low";
}

function buildInputs(metadata) {
  const container = document.getElementById("inputs");
  container.innerHTML = "";
  state.inputElements = {};

  metadata.features.forEach((feature) => {
    const field = document.createElement("div");
    field.className = "field";

    const head = document.createElement("div");
    head.className = "field-head";

    const label = document.createElement("label");
    label.className = "field-label";
    label.htmlFor = `range-${feature.key}`;
    label.textContent = feature.label;

    const unit = document.createElement("span");
    unit.className = "field-unit";
    unit.textContent = feature.unit;

    head.appendChild(label);
    head.appendChild(unit);

    const controls = document.createElement("div");
    controls.className = "field-controls";

    const range = document.createElement("input");
    range.type = "range";
    range.id = `range-${feature.key}`;
    range.min = String(feature.min);
    range.max = String(feature.max);
    range.step = String(feature.step);
    range.value = String(feature.default_value);

    const number = document.createElement("input");
    number.type = "number";
    number.id = `number-${feature.key}`;
    number.min = String(feature.min);
    number.max = String(feature.max);
    number.step = String(feature.step);
    number.value = String(feature.default_value);
    number.setAttribute("aria-label", feature.label);

    range.addEventListener("input", () => {
      number.value = range.value;
      runPrediction();
    });
    number.addEventListener("input", () => {
      const parsed = Number(number.value);
      if (Number.isFinite(parsed)) {
        range.value = String(parsed);
      }
      runPrediction();
    });

    controls.appendChild(range);
    controls.appendChild(number);
    field.appendChild(head);
    field.appendChild(controls);
    container.appendChild(field);

    state.inputElements[feature.key] = { range, number };
  });
}

function readFeatures() {
  const values = [];
  state.metadata.features.forEach((feature) => {
    const entry = state.inputElements[feature.key];
    let value = Number(entry.number.value);
    if (!Number.isFinite(value)) {
      value = feature.default_value;
      entry.number.value = String(value);
      entry.range.value = String(value);
    }
    value = Math.min(Math.max(value, feature.min), feature.max);
    values.push(value);
  });
  return values;
}

function predictProbability(featureVector, model, metadata) {
  const trees = model.learner.gradient_booster.model.trees;
  const baseScore = Number(model.learner.learner_model_param.base_score);
  const clippedBase = Math.min(Math.max(baseScore, 1e-9), 1 - 1e-9);
  let margin = Math.log(clippedBase / (1 - clippedBase));

  for (let t = 0; t < trees.length; t += 1) {
    const tree = trees[t];
    let node = 0;
    while (tree.left_children[node] !== -1) {
      const featureIndex = tree.split_indices[node];
      const threshold = tree.split_conditions[node];
      const value = featureVector[featureIndex];
      if (value < threshold) {
        node = tree.left_children[node];
      } else {
        node = tree.right_children[node];
      }
    }
    margin += tree.split_conditions[node];
  }

  const probability = 1 / (1 + Math.exp(-margin));
  return Math.min(Math.max(probability, 0), 1);
}

function renderPrediction(probability, metadata) {
  const prediction = probability >= 0.5 ? 1 : 0;
  const tier = riskTier(probability, metadata);
  const resultPanel = document.getElementById("result");
  resultPanel.classList.remove("neutral", "maintenance", "normal");
  resultPanel.classList.add(prediction === 1 ? "maintenance" : "normal");

  const label = document.getElementById("result-label");
  label.textContent =
    prediction === 1
      ? "Maintenance Required - Faulty Engine Condition"
      : "Normal Operation";

  document.getElementById("prob-value").textContent = formatPercent(probability);
  document.getElementById("prob-bar").style.width = `${(probability * 100).toFixed(1)}%`;
  document.getElementById("risk-value").textContent = tier;
  document.getElementById("class-value").textContent =
    prediction === 1 ? "1 - Maintenance" : "0 - Normal";

  let recommendation;
  if (prediction === 1) {
    recommendation =
      "Schedule an inspection of engine speed, fuel pressure and lubrication/cooling parameters before the next operating cycle.";
  } else if (tier === "Moderate") {
    recommendation =
      "No immediate failure predicted, but the engine is close to the decision threshold. Monitor the next readings and re-check soon.";
  } else {
    recommendation =
      "Continue normal operation and routine sensor-based monitoring.";
  }
  document.getElementById("recommendation").textContent = recommendation;
}

function renderMetrics(metrics) {
  const container = document.getElementById("metrics");
  container.innerHTML = "";
  const items = [
    ["Accuracy", metrics.accuracy],
    ["Precision", metrics.precision],
    ["Recall", metrics.recall],
    ["F1", metrics.f1],
    ["ROC-AUC", metrics.roc_auc],
  ];
  items.forEach(([name, value]) => {
    if (typeof value !== "number") {
      return;
    }
    const tile = document.createElement("div");
    tile.className = "metric";
    const valueElement = document.createElement("span");
    valueElement.className = "metric-value";
    valueElement.textContent = value.toFixed(3);
    const labelElement = document.createElement("span");
    labelElement.className = "metric-label";
    labelElement.textContent = name;
    tile.appendChild(valueElement);
    tile.appendChild(labelElement);
    container.appendChild(tile);
  });
}

function renderImportance(items) {
  const container = document.getElementById("importance-bars");
  container.innerHTML = "";
  if (!items || items.length === 0) {
    container.textContent = "Feature importance is not available for this model.";
    return;
  }
  const maxImportance = Math.max(...items.map((item) => item.importance), 1e-9);
  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "importance-row";

    const label = document.createElement("span");
    label.textContent = item.label;

    const track = document.createElement("div");
    track.className = "importance-track";
    const fill = document.createElement("div");
    fill.className = "importance-fill";
    fill.style.width = `${((item.importance / maxImportance) * 100).toFixed(1)}%`;
    track.appendChild(fill);

    const value = document.createElement("span");
    value.className = "importance-value";
    value.textContent = item.importance.toFixed(3);

    row.appendChild(label);
    row.appendChild(track);
    row.appendChild(value);
    container.appendChild(row);
  });
}

function runPrediction() {
  if (!state.model || !state.metadata) {
    return;
  }
  const features = readFeatures();
  const probability = predictProbability(features, state.model, state.metadata);
  renderPrediction(probability, state.metadata);
}

function resetInputs() {
  if (!state.metadata) {
    return;
  }
  state.metadata.features.forEach((feature) => {
    const entry = state.inputElements[feature.key];
    entry.range.value = String(feature.default_value);
    entry.number.value = String(feature.default_value);
  });
  runPrediction();
}

async function initialise() {
  try {
    const [modelResponse, metadataResponse] = await Promise.all([
      fetch("model.json"),
      fetch("metadata.json"),
    ]);
    if (!modelResponse.ok || !metadataResponse.ok) {
      throw new Error("Model assets could not be loaded.");
    }
    state.model = await modelResponse.json();
    state.metadata = await metadataResponse.json();

    buildInputs(state.metadata);
    renderMetrics(state.metadata.metrics || {});
    renderImportance(state.metadata.feature_importance || []);

    const modelNote = document.getElementById("model-note");
    modelNote.textContent =
      `${state.metadata.model_name} classifier | cross-validation ROC-AUC ${Number(
        state.metadata.best_cv_score
      ).toFixed(4)} | trained on ${state.metadata.training_rows.toLocaleString()} engine records.`;

    document.getElementById("explain-model").textContent =
      `${state.metadata.model_name} classifier tuned with three-fold cross-validation and selected by ROC-AUC on the engine sensor dataset.`;

    document.getElementById("sensor-form").addEventListener("submit", (event) => {
      event.preventDefault();
      runPrediction();
    });
    document.getElementById("reset-btn").addEventListener("click", resetInputs);

    runPrediction();
  } catch (error) {
    const label = document.getElementById("result-label");
    label.textContent = "Model could not be loaded";
    document.getElementById("recommendation").textContent = String(error.message || error);
  }
}

document.addEventListener("DOMContentLoaded", initialise);
