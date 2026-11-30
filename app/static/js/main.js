const $ = (id) => document.getElementById(id);

const MODEL_NAMES = {
    dummy: "Dummy Regressor",
    gpa_only: "GPA-only Regression",
    linear_regression: "Linear Regression",
    random_forest: "Random Forest",
    linear_without_gpa: "Linear without GPA",
    random_forest_without_gpa: "Forest without GPA"
};

const DEMO_STUDENT = {
    previous_gpa: 2.5,
    motivation_level: 4,
    study_hours_per_day: 2,
    exam_anxiety_score: 8,
    screen_time: 10,
    stress_level: 7,
    sleep_hours: 6,
    exercise_frequency: 2,
    time_management_score: 4,
    attendance_percentage: 65,
    study_environment: "Dorm",
    access_to_tutoring: "No",
    major: "Computer Science",
    part_time_job: "Yes"
};


function formatName(name) {
    return MODEL_NAMES[name] ||
        name.replaceAll("_", " ")
            .replace(/\b\w/g, c => c.toUpperCase())
            .replace(/\bGpa\b/g, "GPA");
}


function element(tag, text = "", className = "") {

    const node = document.createElement(tag);

    node.textContent = text;
    node.className = className;

    return node;
}


function addRow(table, values) {

    const row = element("tr");

    for (const value of values) {
        row.append(element("td", String(value ?? "—")));
    }

    table.append(row);
}


async function requestJSON(url, options = {}) {

    const response = await fetch(url, options);

    const data = await response.json().catch(() => null);

    if (!response.ok) {

        const details = data?.details
            ? Object.entries(data.details)
                .map(([key, value]) => `${formatName(key)}: ${value}`)
                .join(" | ")
            : "";

        throw new Error(
            [data?.error || `HTTP ${response.status}`, details]
                .filter(Boolean)
                .join(" ")
        );
    }

    if (!data) {
        throw new Error("Invalid server response.");
    }

    return data;
}


function postJSON(url, data) {

    return requestJSON(url, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(data)
    });
}


// HOME PAGE

async function loadHome() {

    const report = await requestJSON("/api/metrics");

    $("test-count").textContent =
        report.test_records.toLocaleString();

    $("forest-r2").textContent =
        report.metrics.random_forest.r2.toFixed(4);

    $("linear-mae").textContent =
        report.metrics.linear_regression.mae.toFixed(3);
}


// PREDICTION PAGE

function createField(feature) {

    const wrapper = element("div", "", "col-md-6");

    const label = element(
        "label",
        formatName(feature.name),
        "form-label"
    );

    label.htmlFor = feature.name;

    if (!feature.required) {
        label.textContent += " (optional)";
    }

    let input;

    if (feature.type === "category") {

        input = element("select", "", "form-select");

        const placeholder = element("option", "Select...");
        placeholder.value = "";

        input.append(placeholder);

        for (const option of feature.options) {

            const node = element("option", option);
            node.value = option;

            input.append(node);
        }

    } else {

        input = element("input", "", "form-control");

        input.type = "number";
        input.min = feature.minimum;
        input.max = feature.maximum;
        input.step = "any";

        input.placeholder =
            `${feature.minimum} – ${feature.maximum}`;
    }

    input.id = feature.name;
    input.name = feature.name;
    input.required = feature.required;

    wrapper.append(label, input);

    return wrapper;
}


function renderPrediction(result) {

    const card = element("section", "", "border rounded-3 p-3 mb-3");

    card.append(
        element("small", formatName(result.model), "text-secondary"),
        element("div", `${result.predicted_score.toFixed(2)} / 100`, "score"),
        element(
            "h5",
            `${result.risk_level} academic risk`,
            `risk-${result.risk_level.toLowerCase()}`
        )
    );

    const progress = element("div", "", "progress my-3");
    progress.setAttribute("role", "progressbar");
    progress.setAttribute("aria-label", "Predicted examination score");
    progress.setAttribute("aria-valuenow", result.predicted_score);
    progress.setAttribute("aria-valuemin", "0");
    progress.setAttribute("aria-valuemax", "100");

    const bar = element("div", "", "progress-bar");
    bar.style.width = `${result.predicted_score}%`;

    progress.append(bar);
    card.append(progress);

    card.append(
        element(
            "small",
            `Risk thresholds: ${result.risk_thresholds.high} / ${result.risk_thresholds.low}`,
            "text-secondary"
        )
    );

    card.append(
        element("h6", "Study recommendations", "mt-4")
    );

    const list = element("ul");

    for (const recommendation of result.recommendations) {
        list.append(element("li", recommendation));
    }

    card.append(list);

    card.append(
        element("div", result.disclaimer, "notice")
    );

    return card;
}


async function initializePrediction() {

    const schema = await requestJSON("/api/features");

    const fields = $("student-fields");

    fields.replaceChildren();

    for (const feature of schema.features) {
        fields.append(createField(feature));
    }

    const form = $("prediction-form");

    const buttons = form.querySelectorAll(
        'button[type="submit"]'
    );

    buttons.forEach(button => button.disabled = false);

    $("demo-button").disabled = false;

    $("demo-button").addEventListener("click", () => {

        for (const [name, value] of Object.entries(DEMO_STUDENT)) {

            if ($(name)) {
                $(name).value = value;
            }
        }
    });

    form.addEventListener("submit", async event => {

        event.preventDefault();

        const compare = event.submitter?.value === "compare";

        const student = {};

        for (const feature of schema.features) {

            const value = $(feature.name).value;

            if (value === "") {
                continue;
            }

            student[feature.name] =
                feature.type === "number"
                    ? Number(value)
                    : value;
        }

        const status = $("prediction-status");
        const results = $("prediction-results");

        buttons.forEach(button => button.disabled = true);

        results.replaceChildren();

        status.className = "my-3 text-secondary";
        status.textContent = "Generating prediction...";

        try {

            if (compare) {

                const data = await postJSON("/api/compare", {
                    student
                });

                results.append(
                    renderPrediction(data.linear_regression),
                    renderPrediction(data.random_forest),
                    element(
                        "div",
                        `Model difference: ${data.score_difference.toFixed(2)} points`,
                        "alert alert-primary"
                    )
                );

            } else {

                const data = await postJSON("/api/predict", {
                    model: $("model").value,
                    student
                });

                results.append(renderPrediction(data));
            }

            status.textContent = "Prediction completed and saved.";
            status.className = "my-3 text-success";

        } catch (error) {

            status.textContent = error.message;
            status.className = "my-3 text-danger";

        } finally {

            buttons.forEach(button => button.disabled = false);
        }
    });
}


// DASHBOARD PAGE

let historyChart = null;


async function loadMetrics() {

    const data = await requestJSON("/api/metrics");

    const models = [
        "linear_regression",
        "random_forest"
    ];

    const table = $("metrics-table");

    table.replaceChildren();

    for (const name of models) {

        const metrics = data.metrics[name];

        addRow(table, [
            formatName(name),
            metrics.mae.toFixed(4),
            metrics.rmse.toFixed(4),
            metrics.r2.toFixed(4)
        ]);
    }

    if (window.Chart) {

        new Chart($("metrics-chart"), {
            type: "bar",
            data: {
                labels: models.map(formatName),
                datasets: [
                    {
                        label: "MAE",
                        data: models.map(name =>
                            data.metrics[name].mae
                        ),
                        backgroundColor: "#2563eb"
                    },
                    {
                        label: "RMSE",
                        data: models.map(name =>
                            data.metrics[name].rmse
                        ),
                        backgroundColor: "#0d9488"
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { beginAtZero: true }
                }
            }
        });
    }
}


async function loadHistory() {

    const data = await requestJSON("/api/history?limit=100");

    const table = $("history-table");

    table.replaceChildren();

    if (!data.predictions.length) {

        const row = element("tr");

        const cell = element(
            "td",
            "No predictions saved yet.",
            "text-secondary text-center"
        );

        cell.colSpan = 6;
        row.append(cell);
        table.append(row);
    }

    for (const prediction of data.predictions) {

        addRow(table, [
            prediction.id,
            formatName(prediction.model),
            prediction.predicted_score.toFixed(2),
            prediction.risk_level,
            prediction.comparison_id?.slice(0, 8) || "Individual",
            new Date(prediction.created_at).toLocaleString()
        ]);

        table.lastElementChild.children[3].className =
            `risk-${prediction.risk_level.toLowerCase()}`;
    }

    const recent = data.predictions.slice(0, 20).reverse();

    if (historyChart) {
        historyChart.destroy();
        historyChart = null;
    }

    if (window.Chart && recent.length) {

        historyChart = new Chart($("history-chart"), {

            type: "line",

            data: {
                labels: recent.map(item => `#${item.id}`),

                datasets: [{
                    label: "Predicted score",
                    data: recent.map(item => item.predicted_score),
                    borderColor: "#2563eb",
                    backgroundColor: "#2563eb",
                    tension: 0.2
                }]
            },

            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        min: 0,
                        max: 100
                    }
                }
            }
        });
    }
}


// DATASET PAGE

async function loadDataset() {

    const data = await requestJSON("/api/dataset");

    const summary = data.summary;

    $("dataset-records").textContent =
        summary.records.toLocaleString();

    $("dataset-attributes").textContent =
        summary.attributes;

    $("dataset-mean").textContent =
        summary.exam_scores.mean.toFixed(2);

    $("dataset-perfect").textContent =
        `${summary.exam_scores.perfect_score_percentage.toFixed(2)}%`;

    const records = data.preview;

    if (records.length) {

        const columns = Object.keys(records[0]);

        const heading = element("tr");

        for (const column of columns) {
            heading.append(element("th", formatName(column)));
        }

        $("dataset-head").replaceChildren(heading);

        const body = $("dataset-body");

        body.replaceChildren();

        for (const record of records) {

            addRow(
                body,
                columns.map(column => record[column])
            );
        }
    }

    const attributes = $("attribute-list");

    attributes.replaceChildren();

    for (const name of data.attribute_names) {

        attributes.append(
            element(
                "span",
                formatName(name),
                "badge text-bg-light border p-2"
            )
        );
    }
}


// APPLICATION INITIALIZATION

async function initialize() {

    try {

        if ($("home-stats")) {
            await loadHome();
        }

        if ($("prediction-form")) {
            await initializePrediction();
        }

        if ($("metrics-table")) {

            $("refresh-history").addEventListener(
                "click",
                async () => {
                    try {
                        await loadHistory();
                        $("dashboard-status").textContent = "";
                    } catch (error) {
                        $("dashboard-status").textContent = error.message;
                    }
                }
            );

            await Promise.all([
                loadMetrics(),
                loadHistory()
            ]);
        }

        if ($("dataset-records")) {
            await loadDataset();
        }

    } catch (error) {

        const status =
            $("home-status") ||
            $("prediction-status") ||
            $("dashboard-status") ||
            $("dataset-status");

        if (status) {
            status.textContent = error.message;
            status.className = "alert alert-danger";
        }
    }
}


document.addEventListener("DOMContentLoaded", initialize);