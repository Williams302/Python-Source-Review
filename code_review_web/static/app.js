const form = document.querySelector("#scan-form");
const source = document.querySelector("#source");
const file = document.querySelector("#file");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
const order = document.querySelector("#order");
const submit = form.querySelector('button[type="submit"]');
let report;

function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
}

for (const button of document.querySelectorAll("[data-mode]")) {
    button.addEventListener("click", () => {
        const paste = button.dataset.mode === "paste";
        document.querySelector("#paste").hidden = !paste;
        document.querySelector("#upload").hidden = paste;
        source.disabled = !paste;
        file.disabled = paste;
        for (const option of document.querySelectorAll("[data-mode]")) {
            option.setAttribute("aria-pressed", String(option === button));
        }
        (paste ? source : file).focus();
    });
}

function renderFiles() {
    const queue = order.value === "ai" ? report.review_queue_ai_assisted : report.review_queue_severity;
    const rank = new Map(queue.map((path, index) => [path, index]));
    const position = path => rank.get(path) ?? Infinity;
    const files = [...report.files].sort((a, b) => position(a.path) - position(b.path) || a.path.localeCompare(b.path));
    const rows = files.map(review => {
        const {scan} = review;
        const row = element("details", undefined, "file");
        const count = scan.findings.length;
        const outcome = scan.status === "completed" && count === 0
            ? "completed · zero findings"
            : `${scan.status} · ${count} finding${count === 1 ? "" : "s"}`;
        row.append(element("summary", `${review.path} · ${outcome}`));
        const score = review.ai_score === null ? "" : ` · AI score ${(review.ai_score * 100).toFixed(1)}%`;
        row.append(element("p", `Authorship estimate: ${review.classification}${score}`));
        if (review.classification_error) row.append(element("p", review.classification_error));
        for (const error of scan.errors) row.append(element("p", error));
        if (count) {
            const list = element("ul", undefined, "findings");
            for (const finding of scan.findings) {
                const line = finding.line == null ? "" : ` · line ${finding.line}`;
                const cwe = finding.cwe == null ? "" : ` · CWE-${finding.cwe}`;
                list.append(element("li", `${finding.severity} · ${finding.confidence} confidence · ${finding.rule}${line}${cwe}: ${finding.description}`));
            }
            row.append(list);
        }
        return row;
    });
    document.querySelector("#files").replaceChildren(...rows);
}

function renderReport() {
    const outcomes = report.scan_status_counts;
    document.querySelector("#target").textContent = `${report.target} · Bandit ${report.bandit_version || "unavailable"} · ${report.runtime_seconds}s`;
    const totals = [
        ["Files attempted", report.files_attempted],
        ["Completed scans", outcomes.completed || 0],
        ["Partial or failed", (outcomes.partial || 0) + (outcomes.failed || 0)],
        ["Bandit findings", report.bandit_findings],
    ];
    document.querySelector("#metrics").replaceChildren(...totals.map(([label, value]) => {
        const card = element("div", undefined, "metric");
        card.append(element("strong", value), element("span", label));
        return card;
    }));
    document.querySelector("#excluded").hidden = !report.files_excluded;
    document.querySelector("#exclusions").replaceChildren(...report.excluded.map(item =>
        element("li", `${item.path} · ${item.reason}`)
    ));
    renderFiles();
    results.hidden = false;
    document.querySelector("#results-title").focus();
}

form.addEventListener("submit", async event => {
    event.preventDefault();
    if ((source.disabled && !file.files.length) || (!source.disabled && !source.value.trim())) {
        status.textContent = "Paste Python source or choose a file to review.";
        (source.disabled ? file : source).focus();
        return;
    }
    const data = new FormData(form);
    submit.disabled = true;
    document.querySelector("#clear").disabled = true;
    results.hidden = true;
    report = null;
    status.textContent = "Review running. A project ZIP can take longer than a single file.";
    try {
        const response = await fetch("/scan", {method: "POST", body: data});
        const body = await response.json();
        if (!response.ok) throw new Error(body.error || "Review failed.");
        report = body;
        renderReport();
        status.textContent = "Review finished.";
    } catch (error) {
        status.textContent = error.message || "Review failed. Try again.";
    } finally {
        submit.disabled = false;
        document.querySelector("#clear").disabled = false;
    }
});

order.addEventListener("change", () => { if (report) renderFiles(); });
document.querySelector("#clear").addEventListener("click", () => {
    source.value = "";
    file.value = "";
    report = null;
    results.hidden = true;
    status.textContent = "";
    (source.disabled ? file : source).focus();
});
document.querySelector("#download").addEventListener("click", () => {
    if (!report) return;
    const bytes = Uint8Array.from(atob(report.pdf), character => character.charCodeAt(0));
    const url = URL.createObjectURL(new Blob([bytes], {type: "application/pdf"}));
    const link = element("a");
    link.href = url;
    link.download = "source-review.pdf";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
});
