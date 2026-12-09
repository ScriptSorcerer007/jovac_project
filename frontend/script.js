/*
 * MatSci Predict — frontend logic (Vanilla JavaScript)
 *
 * The form is NOT hardcoded. On page load, /api/schema returns the feature names,
 * categories and training ranges from backend/model_info.json, which was written
 * by train_model.py after inspecting the real Kaggle CSV. The same schema is used
 * to build the form, validate values and display results.
 */

"use strict";

// ---------------------------------------------------------------------------
// Small DOM helpers and application state
// ---------------------------------------------------------------------------
const byId = (id) => document.getElementById(id);
const state = {
  schema: null,
  prediction: null,
  formReady: false,
};

const VALID_PAGES = ["home", "predict", "results", "about"];
const numberFormatter = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 2,
});

// ---------------------------------------------------------------------------
// Page navigation
// ---------------------------------------------------------------------------
function showPage(name, options = {}) {
  const pageName = VALID_PAGES.includes(name) ? name : "home";

  document.querySelectorAll(".page").forEach((page) => {
    const isTarget = page.id === `page-${pageName}`;
    page.hidden = !isTarget;
    page.classList.toggle("is-active", isTarget);
  });

  document.querySelectorAll(".nav-link").forEach((link) => {
    const isActive = link.dataset.page === pageName;
    link.classList.toggle("is-active", isActive);
    if (isActive) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  });

  document.title = `${
    pageName.charAt(0).toUpperCase() + pageName.slice(1)
  } — MatSci Predict`;

  if (options.scroll !== false) {
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
}

function navigate(name) {
  if (!VALID_PAGES.includes(name)) {
    name = "home";
  }
  if (window.location.hash === `#${name}`) {
    showPage(name);
  } else {
    window.location.hash = name;
  }
}

function routeFromHash() {
  const hash = window.location.hash.replace("#", "");
  showPage(VALID_PAGES.includes(hash) ? hash : "home", { scroll: false });
}

document.addEventListener("click", (event) => {
  const trigger = event.target.closest("[data-page]");
  if (!trigger) return;
  event.preventDefault();
  navigate(trigger.dataset.page);
});

window.addEventListener("hashchange", routeFromHash);

// ---------------------------------------------------------------------------
// Backend communication helpers
// ---------------------------------------------------------------------------
async function readJson(response) {
  try {
    return await response.json();
  } catch (error) {
    return {};
  }
}

function describeError(data, fallback) {
  if (data && Array.isArray(data.details) && data.details.length > 0) {
    return data.details;
  }
  if (data && data.error) {
    return [data.error];
  }
  return [fallback];
}

function showFormAlert(title, details) {
  const alertBox = byId("form-alert");
  byId("form-alert-title").textContent = title;

  const list = byId("form-alert-details");
  list.innerHTML = "";
  details.forEach((message) => {
    const item = document.createElement("li");
    item.textContent = message;
    list.appendChild(item);
  });

  alertBox.hidden = false;
  alertBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function clearFormAlert() {
  byId("form-alert").hidden = true;
  byId("form-alert-details").innerHTML = "";
}

// ---------------------------------------------------------------------------
// Health check
// ---------------------------------------------------------------------------
async function checkHealth() {
  const statusBox = byId("model-status");
  const statusText = byId("model-status-text");

  try {
    const response = await fetch("/health", { headers: { Accept: "application/json" } });
    const data = await readJson(response);

    if (response.ok && data.status === "ok") {
      statusBox.classList.remove("is-error");
      statusBox.classList.add("is-ready");
      statusText.textContent = "Model ready";
      statusBox.title = `${data.selected_model} · target: ${data.target} (${data.unit})`;
    } else {
      statusBox.classList.remove("is-ready");
      statusBox.classList.add("is-error");
      statusText.textContent = "Model unavailable";
      statusBox.title = data.error || "The backend is running but the model is not loaded.";
    }
  } catch (error) {
    statusBox.classList.remove("is-ready");
    statusBox.classList.add("is-error");
    statusText.textContent = "Backend offline";
    statusBox.title = "Could not reach the Flask server.";
  }
}

// ---------------------------------------------------------------------------
// Load schema and build every dynamic part of the interface
// ---------------------------------------------------------------------------
async function loadSchema() {
  const loading = byId("schema-loading");

  try {
    const response = await fetch("/api/schema", { headers: { Accept: "application/json" } });
    const data = await readJson(response);

    if (!response.ok || !data.success) {
      throw new Error(describeError(data, "Could not load the model schema.").join(" "));
    }

    state.schema = data;
    buildForm(data);
    renderModelSummary(data);
    renderRangeList(data);
    renderComparison(data);

    loading.hidden = true;
    byId("prediction-form").hidden = false;
    state.formReady = true;
  } catch (error) {
    loading.hidden = true;
    showFormAlert(
      "The prediction model is not available.",
      [
        error.message,
        "Run 'python train_model.py' in the project root, then restart the Flask server.",
      ]
    );
  }
}

function buildForm(schema) {
  const container = byId("form-fields");
  container.innerHTML = "";

  schema.features.forEach((feature) => {
    const field = document.createElement("div");
    field.className = "field";
    field.dataset.feature = feature.name;

    const inputId = `field-${feature.name}`;

    const label = document.createElement("label");
    label.htmlFor = inputId;

    const labelText = document.createElement("span");
    labelText.className = "field-label-text";
    labelText.appendChild(document.createTextNode(feature.label));

    const required = document.createElement("span");
    required.className = "required-mark";
    required.textContent = "*";
    required.setAttribute("aria-hidden", "true");
    labelText.appendChild(required);
    label.appendChild(labelText);

    const unit = document.createElement("span");
    unit.className = "field-unit";
    unit.textContent = feature.type === "categorical" ? "category" : feature.unit || "";
    label.appendChild(unit);

    field.appendChild(label);

    if (feature.type === "categorical") {
      const select = document.createElement("select");
      select.id = inputId;
      select.name = feature.name;
      select.required = true;

      feature.categories.forEach((category) => {
        const option = document.createElement("option");
        option.value = category;
        option.textContent = category;
        if (category === feature.default) {
          option.selected = true;
          option.defaultSelected = true;
        }
        select.appendChild(option);
      });

      field.appendChild(select);
    } else {
      const input = document.createElement("input");
      input.type = "number";
      input.id = inputId;
      input.name = feature.name;
      input.required = true;
      input.min = String(feature.min);
      input.max = String(feature.max);
      input.step = String(feature.step);
      input.defaultValue = String(feature.default);
      input.value = String(feature.default);
      input.inputMode = feature.step === 1 ? "numeric" : "decimal";
      input.autocomplete = "off";

      field.appendChild(input);
    }

    const hint = document.createElement("div");
    hint.className = "field-hint";

    const description = document.createElement("span");
    description.textContent = feature.description;
    hint.appendChild(description);

    const range = document.createElement("span");
    range.className = "range";
    if (feature.type === "categorical") {
      range.textContent = `${feature.categories.length} options`;
    } else {
      range.textContent = `${feature.min} – ${feature.max} ${feature.unit}`;
    }
    hint.appendChild(range);

    field.appendChild(hint);

    const errorMessage = document.createElement("p");
    errorMessage.className = "field-error";
    errorMessage.id = `error-${feature.name}`;
    field.appendChild(errorMessage);

    container.appendChild(field);
  });
}

function applyDefaultValues(schema) {
  if (!schema) return;
  schema.features.forEach((feature) => {
    const input = byId(`field-${feature.name}`);
    if (!input) return;
    input.value =
      feature.type === "categorical" ? feature.default : String(feature.default);
  });
}

function formatMetric(value) {
  return Number(value).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

function renderModelSummary(schema) {
  const rows = schema.dataset.rows;
  const features = schema.features;
  const selected = schema.metrics.models[schema.selected_model];
  const test = selected.test;

  byId("stat-rows").textContent = Number(rows).toLocaleString("en-US");
  byId("stat-features").textContent = String(features.length);
  byId("stat-r2").textContent = Number(test.r2).toFixed(4);
  byId("stat-model").textContent = schema.selected_model_label;

  byId("aside-model").textContent = schema.selected_model_label;
  byId("aside-target").textContent =
    `Target: ${schema.target.label} (${schema.target.unit})`;

  const metricsList = byId("aside-metrics");
  metricsList.innerHTML = "";

  [
    ["Test R²", Number(test.r2).toFixed(4)],
    ["Test RMSE", `${formatMetric(test.rmse)} MPa`],
    ["Test MAE", `${formatMetric(test.mae)} MPa`],
  ].forEach(([label, value]) => {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    term.textContent = label;
    const definition = document.createElement("dd");
    definition.textContent = value;
    row.append(term, definition);
    metricsList.appendChild(row);
  });

  byId("aside-split").textContent =
    `${(1 - schema.train_test_split.test_size) * 100}:${schema.train_test_split.test_size * 100} ` +
    `train-test split · random_state = ${schema.train_test_split.random_state}`;
}

function renderRangeList(schema) {
  const list = byId("range-list");
  list.innerHTML = "";

  schema.features
    .filter((feature) => feature.type === "numeric")
    .forEach((feature) => {
      const item = document.createElement("li");

      const name = document.createElement("span");
      name.className = "range-name";
      name.textContent = feature.label;

      const value = document.createElement("span");
      value.className = "range-value";
      value.textContent = `${feature.min} – ${feature.max} ${feature.unit}`;

      item.append(name, value);
      list.appendChild(item);
    });
}

function renderComparison(schema) {
  const body = byId("comparison-body");
  body.innerHTML = "";

  const modelLabels = {
    linear_regression: "Linear Regression",
    random_forest: "Random Forest Regressor",
  };

  Object.entries(schema.metrics.models).forEach(([key, result]) => {
    const test = result.test;
    const isSelected = key === schema.selected_model;
    const row = document.createElement("tr");
    if (isSelected) row.classList.add("is-selected");

    const nameCell = document.createElement("td");
    nameCell.textContent = modelLabels[key] || key;

    const maeCell = document.createElement("td");
    maeCell.textContent = formatMetric(test.mae);

    const rmseCell = document.createElement("td");
    rmseCell.textContent = formatMetric(test.rmse);

    const mseCell = document.createElement("td");
    mseCell.textContent = Number(test.mse).toLocaleString("en-US", {
      maximumFractionDigits: 2,
    });

    const r2Cell = document.createElement("td");
    r2Cell.textContent = Number(test.r2).toFixed(4);

    const statusCell = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = `model-pill${isSelected ? " is-selected" : ""}`;
    badge.textContent = isSelected ? "Selected" : "Compared";
    statusCell.appendChild(badge);

    row.append(nameCell, maeCell, rmseCell, mseCell, r2Cell, statusCell);
    body.appendChild(row);
  });
}

// ---------------------------------------------------------------------------
// Form validation and submission
// ---------------------------------------------------------------------------
function clearFieldErrors() {
  document.querySelectorAll(".field").forEach((field) => {
    field.classList.remove("has-error");
    const error = field.querySelector(".field-error");
    if (error) error.textContent = "";
  });
}

function setFieldError(field, message) {
  field.classList.add("has-error");
  const error = field.querySelector(".field-error");
  if (error) error.textContent = message;
}

function collectFormValues(schema) {
  const payload = {};
  const errors = [];
  let firstInvalidField = null;

  schema.features.forEach((feature) => {
    const field = document.querySelector(`.field[data-feature="${feature.name}"]`);
    const input = byId(`field-${feature.name}`);
    if (!field || !input) {
      errors.push(`Field '${feature.label}' could not be found.`);
      return;
    }

    const rawValue = input.value.trim();

    if (feature.type === "categorical") {
      if (!feature.categories.includes(rawValue)) {
        setFieldError(field, `Choose a valid ${feature.label.toLowerCase()}.`);
        errors.push(`${feature.label}: choose one of the listed categories.`);
        firstInvalidField = firstInvalidField || input;
      } else {
        payload[feature.name] = rawValue;
      }
      return;
    }

    if (rawValue === "") {
      setFieldError(field, `${feature.label} is required.`);
      errors.push(`${feature.label} is required.`);
      firstInvalidField = firstInvalidField || input;
      return;
    }

    const number = Number(rawValue);
    if (!Number.isFinite(number)) {
      setFieldError(field, "Enter a valid number.");
      errors.push(`${feature.label} must be a number.`);
      firstInvalidField = firstInvalidField || input;
      return;
    }

    if (number < feature.min || number > feature.max) {
      setFieldError(field, `Must be between ${feature.min} and ${feature.max} ${feature.unit}.`.trim());
      errors.push(
        `${feature.label}: allowed dataset range is ${feature.min} to ${feature.max} ${feature.unit}.`.trim()
      );
      firstInvalidField = firstInvalidField || input;
      return;
    }

    if (feature.name === "layer_count" && !Number.isInteger(number)) {
      setFieldError(field, "Use a whole number of layers.");
      errors.push("Number of Layers must be a whole number.");
      firstInvalidField = firstInvalidField || input;
      return;
    }

    payload[feature.name] = number;
  });

  return { payload, errors, firstInvalidField };
}

function setSubmitLoading(isLoading) {
  const button = byId("predict-button");
  const spinner = byId("predict-spinner");
  const label = byId("predict-button-label");

  button.disabled = isLoading;
  spinner.hidden = !isLoading;
  label.textContent = isLoading ? "Running the model…" : "Predict tensile strength";
}

async function handlePredictionSubmit(event) {
  event.preventDefault();
  clearFormAlert();
  clearFieldErrors();

  if (!state.schema) {
    showFormAlert("The feature schema is not loaded.", [
      "Run 'python train_model.py' and restart the Flask server.",
    ]);
    return;
  }

  const { payload, errors, firstInvalidField } = collectFormValues(state.schema);

  if (errors.length > 0) {
    showFormAlert("Please correct the following values:", errors);
    if (firstInvalidField) firstInvalidField.focus();
    return;
  }

  setSubmitLoading(true);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
    });
    const data = await readJson(response);

    if (!response.ok || !data.success) {
      throw new Error(describeError(data, "The prediction request failed.").join(" "));
    }

    state.prediction = data;
    renderResults(data);
    navigate("results");
    checkHealth();
  } catch (error) {
    showFormAlert("Prediction could not be completed.", [error.message]);
  } finally {
    setSubmitLoading(false);
  }
}

// ---------------------------------------------------------------------------
// Results rendering
// ---------------------------------------------------------------------------
function formatInputValue(feature, value) {
  if (feature.type === "categorical") {
    return value;
  }
  const formatted = Number(value).toLocaleString("en-US", {
    maximumFractionDigits: 4,
  });
  return feature.unit ? `${formatted} ${feature.unit}` : formatted;
}

function renderResults(data) {
  const prediction = data.prediction;
  const schema = state.schema;

  byId("results-empty").hidden = true;
  byId("results-content").hidden = false;

  byId("result-value").textContent = numberFormatter.format(prediction.tensile_strength_mpa);
  byId("result-model").textContent = prediction.model;
  byId("result-caption").textContent =
    `Generated by the ${prediction.model} on ${new Date().toLocaleString()}.`;

  const inputsList = byId("result-inputs");
  inputsList.innerHTML = "";

  schema.features.forEach((feature) => {
    const value = data.inputs[feature.name];
    if (value === undefined) return;

    const row = document.createElement("div");
    const term = document.createElement("dt");
    term.textContent = feature.label;

    const definition = document.createElement("dd");
    definition.textContent = formatInputValue(feature, value);

    row.append(term, definition);
    inputsList.appendChild(row);
  });
}

function resetPrediction() {
  state.prediction = null;
  clearFormAlert();
  clearFieldErrors();

  const form = byId("prediction-form");
  if (form) {
    form.reset();
    applyDefaultValues(state.schema);
  }

  byId("results-content").hidden = true;
  byId("results-empty").hidden = false;

  const firstInput = document.querySelector("#form-fields input, #form-fields select");
  if (firstInput) firstInput.focus();
}

// ---------------------------------------------------------------------------
// Event listeners and startup
// ---------------------------------------------------------------------------
byId("prediction-form").addEventListener("submit", handlePredictionSubmit);

byId("reset-button").addEventListener("click", () => {
  byId("prediction-form").reset();
  applyDefaultValues(state.schema);
  clearFieldErrors();
  clearFormAlert();
});

byId("new-prediction-button").addEventListener("click", () => {
  resetPrediction();
  navigate("predict");
});

routeFromHash();
checkHealth();
loadSchema();
