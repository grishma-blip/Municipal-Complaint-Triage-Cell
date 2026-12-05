/* =========================================================
   Ambergate Municipal Complaint Triage Cell — Frontend JS
   Plain, readable Vanilla JS using Fetch API + DOM methods.
   All user/API strings are inserted with `.textContent` to
   prevent XSS and keep DOM updates clean and fast.
   ========================================================= */

'use strict';

const PRESET_COMPLAINTS = {
  water:
    'There is a major water leakage near Sector 15, Navi Mumbai. Complaint reference number MC1023. Reported on 4 December 2026.',
  electric:
    'Exposed live copper wires hanging low outside Silvercreek Enclave Gate 2, sparking whenever wind blows. Please send emergency team! Ref #AG-4091.',
  park:
    'Could the parks office share the weekend community yoga booking rules? Sent on 2026-11-18.',
};

const PRIORITY_BADGE_CLASS = {
  High: 'badge-high',
  Medium: 'badge-medium',
  Low: 'badge-low',
};

const appState = {
  status: null,
  dataset: null,
  evaluation: null,
  activeReportTab: 'zero_shot',
};

// ---------------------------------------------------------
// Helper: Safe DOM Element Builder
// ---------------------------------------------------------
function el(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  if (options.className) node.className = options.className;
  if (options.text !== undefined) node.textContent = options.text;
  if (options.attrs) {
    for (const [k, v] of Object.entries(options.attrs)) {
      node.setAttribute(k, String(v));
    }
  }
  for (const child of children) {
    if (child !== null && child !== undefined) {
      node.append(child);
    }
  }
  return node;
}

function makePriorityBadge(priority) {
  const cls = PRIORITY_BADGE_CLASS[priority] ?? 'badge-invalid';
  return el('span', {
    className: `priority-badge ${cls}`,
    text: `${priority} Priority`,
  });
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    signal: AbortSignal.timeout(120_000),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || `HTTP ${response.status}`);
  }
  return data;
}

// ---------------------------------------------------------
// Navigation (5 Pages)
// ---------------------------------------------------------
function showPage(pageName) {
  for (const section of document.querySelectorAll('.page-view')) {
    section.hidden = section.id !== `page-${pageName}`;
  }
  for (const btn of document.querySelectorAll('.nav-btn')) {
    const isCurrent = btn.dataset.page === pageName;
    if (isCurrent) {
      btn.setAttribute('aria-current', 'page');
    } else {
      btn.removeAttribute('aria-current');
    }
  }
}

// ---------------------------------------------------------
// Mode Controls (Live Gemini API vs Demo Mode)
// ---------------------------------------------------------
function updateModeUI() {
  const modeSelect = document.getElementById('mode-select');
  const modelSelect = document.getElementById('model-select');
  const pill = document.getElementById('mode-status-pill');
  const analyzeNotice = document.getElementById('analyze-mode-notice');

  const isDemo = modeSelect.value === 'demo';
  modelSelect.disabled = isDemo;
  analyzeNotice.hidden = !isDemo;

  if (isDemo) {
    pill.textContent = 'Demo Mode (Simulated)';
    pill.className = 'status-pill status-demo';
  } else {
    pill.textContent = `Live Gemini (${modelSelect.value})`;
    pill.className = 'status-pill status-live';
  }
}

// ---------------------------------------------------------
// Page 1: Dashboard Charts
// ---------------------------------------------------------
function renderHorizontalBars(containerId, items, fillClass = '') {
  const container = document.getElementById(containerId);
  const maxVal = Math.max(...items.map((item) => item.value), 1);

  const rows = items.map((item) => {
    const pct = Math.round((item.value / maxVal) * 100);
    const fill = el('div', {
      className: `bar-fill ${item.fillClass ?? fillClass}`.trim(),
      attrs: { style: `--fill-pct: ${pct}%` },
    });
    return el(
      'div',
      { className: 'bar-row' },
      el('span', { className: 'bar-label', text: item.label, attrs: { title: item.label } }),
      el('div', { className: 'bar-track' }, fill),
      el('span', { className: 'bar-count', text: item.display ?? String(item.value) }),
    );
  });

  container.replaceChildren(...rows);
}

function renderStackedDeptChart(breakdown) {
  const container = document.getElementById('chart-dept-stacked');
  const legend = el(
    'div',
    { className: 'legend-row' },
    el('span', { className: 'legend-item' }, el('span', { className: 'legend-swatch bar-fill-high' }), 'High'),
    el('span', { className: 'legend-item' }, el('span', { className: 'legend-swatch bar-fill-medium' }), 'Medium'),
    el('span', { className: 'legend-item' }, el('span', { className: 'legend-swatch bar-fill-low' }), 'Low'),
  );

  const rows = Object.entries(breakdown).map(([dept, counts]) => {
    const total = counts.High + counts.Medium + counts.Low || 1;
    const track = el(
      'div',
      { className: 'bar-track' },
      el('div', { className: 'bar-fill bar-fill-high', attrs: { style: `--fill-pct: ${(counts.High / total) * 100}%` } }),
      el('div', { className: 'bar-fill bar-fill-medium', attrs: { style: `--fill-pct: ${(counts.Medium / total) * 100}%` } }),
      el('div', { className: 'bar-fill bar-fill-low', attrs: { style: `--fill-pct: ${(counts.Low / total) * 100}%` } }),
    );
    return el(
      'div',
      { className: 'bar-row' },
      el('span', { className: 'bar-label', text: dept }),
      track,
      el('span', { className: 'bar-count', text: `${counts.High}/${counts.Medium}/${counts.Low}` }),
    );
  });

  container.replaceChildren(legend, ...rows);
}

function renderPriorityDonut(prioCounts) {
  const container = document.getElementById('chart-prio-donut');
  const total = (prioCounts.High + prioCounts.Medium + prioCounts.Low) || 1;
  const r = 64;
  const circumference = 2 * Math.PI * r;

  const segments = [
    { label: 'High', value: prioCounts.High, color: '#b91c1c' },
    { label: 'Medium', value: prioCounts.Medium, color: '#b45309' },
    { label: 'Low', value: prioCounts.Low, color: '#047857' },
  ];

  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', '0 0 160 160');
  svg.setAttribute('class', 'donut-svg');
  svg.setAttribute('aria-label', 'Priority distribution donut chart');

  let offset = 0;
  for (const seg of segments) {
    const arcLen = (seg.value / total) * circumference;
    const circle = document.createElementNS(svgNS, 'circle');
    circle.setAttribute('cx', '80');
    circle.setAttribute('cy', '80');
    circle.setAttribute('r', String(r));
    circle.setAttribute('fill', 'transparent');
    circle.setAttribute('stroke', seg.color);
    circle.setAttribute('stroke-width', '24');
    circle.setAttribute('stroke-dasharray', `${arcLen} ${circumference}`);
    circle.setAttribute('stroke-dashoffset', String(-offset));
    circle.setAttribute('transform', 'rotate(-90 80 80)');
    svg.appendChild(circle);
    offset += arcLen;
  }

  const labelList = el(
    'ul',
    { className: 'clean-list' },
    ...segments.map((s) =>
      el(
        'li',
        {},
        el('strong', { text: `${s.label}: ` }),
        `${s.value} (${Math.round((s.value / total) * 100)}%)`,
      ),
    ),
  );

  container.replaceChildren(svg, labelList);
}

function renderDashboard(dataset) {
  document.getElementById('kpi-total').textContent = String(dataset.total_complaints);
  document.getElementById('kpi-depts').textContent = String(dataset.num_departments);
  document.getElementById('kpi-high').textContent = String(dataset.priority_counts.High);
  document.getElementById('kpi-medium').textContent = String(dataset.priority_counts.Medium);
  document.getElementById('kpi-low').textContent = String(dataset.priority_counts.Low);

  const deptItems = Object.entries(dataset.department_counts).map(([label, value]) => ({
    label,
    value,
  }));
  renderHorizontalBars('chart-dept-bars', deptItems);

  const prioItems = [
    { label: 'High', value: dataset.priority_counts.High, fillClass: 'bar-fill-high' },
    { label: 'Medium', value: dataset.priority_counts.Medium, fillClass: 'bar-fill-medium' },
    { label: 'Low', value: dataset.priority_counts.Low, fillClass: 'bar-fill-low' },
  ];
  renderHorizontalBars('chart-prio-bars', prioItems);

  renderStackedDeptChart(dataset.department_priority_breakdown);
  renderPriorityDonut(dataset.priority_counts);
}

// ---------------------------------------------------------
// Page 2: Complaint Analysis (3 Strategies Side-by-Side)
// ---------------------------------------------------------
function buildStrategyCard(res) {
  const card = el('article', { className: 'strategy-card' });
  card.append(
    el('h3', { text: res.strategy_label }),
    el('span', {
      className: 'field-hint',
      text: res.is_demo
        ? 'Mode: Demo Mode (Simulated — Not Gemini API)'
        : `Mode: Live Gemini API (${res.model_name})`,
    }),
  );

  if (!res.success) {
    card.append(
      el(
        'div',
        { className: 'banner banner-error' },
        el('strong', { text: `API / Input Error (${res.error_type || 'error'}): ` }),
        res.error_message || 'Request failed.',
      ),
    );
    return card;
  }

  const ext = res.extracted;
  card.append(makePriorityBadge(ext.priority));

  if (!ext.is_valid_json) {
    card.append(
      el('div', { className: 'banner banner-warning', text: `Malformed JSON: ${ext.parse_error}` }),
    );
  }
  for (const warning of ext.validation_warnings || []) {
    card.append(el('div', { className: 'banner banner-warning', text: warning }));
  }

  const dl = el(
    'dl',
    { className: 'meta-dl' },
    el('dt', { text: 'Department' }),
    el('dd', { text: ext.department }),
    el('dt', { text: 'Location' }),
    el('dd', { text: ext.location }),
    el('dt', { text: 'Date' }),
    el('dd', { text: ext.complaint_date }),
    el('dt', { text: 'Reference #' }),
    el('dd', { text: ext.reference_number }),
    el('dt', { text: 'Summary' }),
    el('dd', { text: ext.summary }),
  );

  const explanation = el(
    'div',
    { className: 'explanation-box' },
    el('strong', { text: 'Decision Explanation: ' }),
    ext.decision_explanation,
  );

  const rawDetails = el(
    'details',
    {},
    el('summary', { text: 'View Raw JSON Output' }),
    el('pre', {}, el('code', { text: res.raw_response })),
  );

  card.append(
    dl,
    explanation,
    el('span', { className: 'field-hint', text: `Response Time: ${res.latency_seconds.toFixed(4)}s` }),
    rawDetails,
  );
  return card;
}

async function handleAnalyzeSubmit(event) {
  event.preventDefault();
  const textarea = document.getElementById('complaint-input');
  const errorEl = document.getElementById('complaint-error');
  const statusEl = document.getElementById('analyze-status');
  const submitBtn = document.getElementById('analyze-submit-btn');
  const grid = document.getElementById('analyze-results-grid');

  const text = textarea.value.trim();
  if (!text) {
    textarea.setAttribute('aria-invalid', 'true');
    errorEl.hidden = false;
    textarea.focus();
    return;
  }

  textarea.removeAttribute('aria-invalid');
  errorEl.hidden = true;
  submitBtn.disabled = true;
  statusEl.textContent = 'Running Zero-Shot, Few-Shot, and CoT-Style independently...';

  try {
    const payload = await fetchJson('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        complaint_text: text,
        mode: document.getElementById('mode-select').value,
        model: document.getElementById('model-select').value,
      }),
    });

    const cards = ['zero_shot', 'few_shot', 'cot_style'].map((key) =>
      buildStrategyCard(payload.results[key]),
    );
    grid.replaceChildren(...cards);
    statusEl.textContent = 'Analysis complete.';
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    submitBtn.disabled = false;
  }
}

// ---------------------------------------------------------
// Page 3 & Page 5: Strategy Comparison & Detailed Evaluation
// ---------------------------------------------------------
function renderGroupedMetricChart(containerId, metricsMap, metricSpecs) {
  const container = document.getElementById(containerId);
  const legend = el(
    'div',
    { className: 'legend-row' },
    el('span', { className: 'legend-item' }, el('span', { className: 'legend-swatch bar-fill-zero' }), 'Zero-Shot'),
    el('span', { className: 'legend-item' }, el('span', { className: 'legend-swatch bar-fill-few' }), 'Few-Shot'),
    el('span', { className: 'legend-item' }, el('span', { className: 'legend-swatch bar-fill-cot' }), 'CoT-Style'),
  );

  const blocks = metricSpecs.map(({ label, field }) => {
    const block = el('div', {}, el('strong', { text: label }));
    const subRows = [
      { name: 'Zero-Shot', val: (metricsMap.zero_shot?.[field] ?? 0) * 100, cls: 'bar-fill-zero' },
      { name: 'Few-Shot', val: (metricsMap.few_shot?.[field] ?? 0) * 100, cls: 'bar-fill-few' },
      { name: 'CoT-Style', val: (metricsMap.cot_style?.[field] ?? 0) * 100, cls: 'bar-fill-cot' },
    ].map((r) =>
      el(
        'div',
        { className: 'bar-row' },
        el('span', { className: 'bar-label', text: r.name }),
        el(
          'div',
          { className: 'bar-track' },
          el('div', { className: `bar-fill ${r.cls}`, attrs: { style: `--fill-pct: ${Math.min(100, r.val)}%` } }),
        ),
        el('span', { className: 'bar-count', text: `${r.val.toFixed(1)}%` }),
      ),
    );
    block.append(...subRows);
    return block;
  });

  container.replaceChildren(legend, ...blocks);
}

function renderConfusionMatrix(containerId, title, labels, matrix) {
  const container = document.getElementById(containerId);
  const heading = el('h4', { text: title });

  const table = el('table', { className: 'cm-table' });
  const headRow = el('tr', {}, el('th', { text: 'Actual \\ Pred' }));
  for (const lbl of labels) {
    headRow.append(el('th', { text: lbl.slice(0, 12) }));
  }

  const tbody = el('tbody');
  matrix.forEach((rowVals, i) => {
    const tr = el('tr', {}, el('th', { text: labels[i].slice(0, 14) }));
    const rowMax = Math.max(...rowVals, 1);
    rowVals.forEach((val, j) => {
      const intensity = val > 0 ? Math.max(0.12, val / rowMax) : 0;
      const bg = i === j && val > 0 ? `rgb(37 99 235 / ${intensity * 0.35})` : val > 0 ? `rgb(217 119 6 / ${intensity * 0.25})` : 'transparent';
      tr.append(
        el('td', {
          text: String(val),
          attrs: { style: `--cell-bg: ${bg}; --cell-weight: ${i === j ? '700' : '400'}` },
        }),
      );
    });
    tbody.append(tr);
  });

  table.append(el('thead', {}, headRow), tbody);
  const wrapper = el('div', { className: 'table-wrapper', attrs: { tabindex: '0', role: 'region', 'aria-label': title } }, table);
  container.replaceChildren(heading, wrapper);
}

function renderReportPanel(strategyKey) {
  const evalData = appState.evaluation;
  const panel = document.getElementById('report-tabpanel');
  if (!evalData || !evalData.metrics?.[strategyKey]) {
    panel.replaceChildren(el('p', { text: 'No metrics available for this strategy.' }));
    return;
  }

  const m = evalData.metrics[strategyKey];
  panel.setAttribute('aria-labelledby', `tab-${strategyKey}`);

  const statsRow = el(
    'p',
    { className: 'inline-status' },
    `Successful Predictions: ${m.successful_predictions}/${m.total_records} | Failed API Requests: ${m.failed_api_requests} | Valid JSON: ${m.valid_json_predictions} | Total Time: ${m.total_processing_time_sec}s`,
  );

  const buildReportTable = (title, reportObj) => {
    const tbl = el('table');
    const thead = el(
      'thead',
      {},
      el('tr', {}, el('th', { text: 'Class' }), el('th', { text: 'Precision' }), el('th', { text: 'Recall' }), el('th', { text: 'F1-Score' }), el('th', { text: 'Support' })),
    );
    const tbody = el('tbody');
    for (const [cls, vals] of Object.entries(reportObj || {})) {
      if (typeof vals !== 'object' || vals === null) continue;
      tbody.append(
        el(
          'tr',
          {},
          el('td', { text: cls }),
          el('td', { text: Number(vals.precision ?? 0).toFixed(3) }),
          el('td', { text: Number(vals.recall ?? 0).toFixed(3) }),
          el('td', { text: Number(vals['f1-score'] ?? 0).toFixed(3) }),
          el('td', { text: String(vals.support ?? '') }),
        ),
      );
    }
    tbl.append(thead, tbody);
    return el('div', { className: 'mt-1' }, el('h4', { text: title }), el('div', { className: 'table-wrapper' }, tbl));
  };

  panel.replaceChildren(
    statsRow,
    buildReportTable('Department Classification Report', m.department_report),
    buildReportTable('Priority Classification Report', m.priority_report),
  );
}

function renderEvaluationViews(evalData) {
  appState.evaluation = evalData;
  document.getElementById('compare-content').hidden = false;
  document.getElementById('results-empty-notice').hidden = true;
  document.getElementById('results-body').hidden = false;

  const modeBanner = document.getElementById('eval-mode-banner');
  modeBanner.className = evalData.is_demo ? 'banner banner-warning' : 'banner banner-info';
  modeBanner.textContent = evalData.is_demo
    ? `Demo Mode (Simulated) evaluation from ${evalData.timestamp_utc} — Seed ${evalData.random_seed}, ${evalData.evaluated_count} complaints. Not live Gemini API results.`
    : `Live Gemini API (${evalData.model_name}) evaluation from ${evalData.timestamp_utc} — Seed ${evalData.random_seed}, ${evalData.evaluated_count} complaints.`;

  const bestBanner = document.getElementById('best-strategy-banner');
  bestBanner.textContent = `Best-Performing Strategy (measured composite score): ${evalData.best_strategy_label}`;

  // Comparison Table
  const rows = evalData.summary_rows || [];
  if (rows.length > 0) {
    const cols = Object.keys(rows[0]);
    const headTr = el('tr', {}, ...cols.map((c) => el('th', { text: c })));
    document.getElementById('comparison-thead').replaceChildren(headTr);

    const bodyTrs = rows.map((r) =>
      el('tr', {}, ...cols.map((c) => el('td', { text: String(r[c] ?? '') }))),
    );
    document.getElementById('comparison-tbody').replaceChildren(...bodyTrs);
  }

  renderGroupedMetricChart('chart-compare-acc', evalData.metrics, [
    { label: 'Department Accuracy', field: 'department_accuracy' },
    { label: 'Priority Accuracy', field: 'priority_accuracy' },
    { label: 'Location Extraction', field: 'location_accuracy' },
    { label: 'Date Extraction', field: 'date_accuracy' },
    { label: 'Reference Extraction', field: 'reference_accuracy' },
  ]);

  renderGroupedMetricChart('chart-compare-f1', evalData.metrics, [
    { label: 'Department Macro F1', field: 'department_f1' },
    { label: 'Priority Macro F1', field: 'priority_f1' },
  ]);

  renderHorizontalBars('chart-compare-latency', [
    {
      label: 'Zero-Shot',
      value: evalData.metrics.zero_shot?.avg_response_time_sec ?? 0,
      display: `${(evalData.metrics.zero_shot?.avg_response_time_sec ?? 0).toFixed(4)}s`,
      fillClass: 'bar-fill-zero',
    },
    {
      label: 'Few-Shot',
      value: evalData.metrics.few_shot?.avg_response_time_sec ?? 0,
      display: `${(evalData.metrics.few_shot?.avg_response_time_sec ?? 0).toFixed(4)}s`,
      fillClass: 'bar-fill-few',
    },
    {
      label: 'CoT-Style',
      value: evalData.metrics.cot_style?.avg_response_time_sec ?? 0,
      display: `${(evalData.metrics.cot_style?.avg_response_time_sec ?? 0).toFixed(4)}s`,
      fillClass: 'bar-fill-cot',
    },
  ]);

  const cmStrat = document.getElementById('cm-strategy-select').value;
  const cmMetrics = evalData.metrics[cmStrat];
  if (cmMetrics && appState.status) {
    renderConfusionMatrix(
      'cm-dept-container',
      `${cmMetrics.strategy_label} — Department Confusion Matrix`,
      appState.status.departments,
      cmMetrics.department_confusion_matrix,
    );
    renderConfusionMatrix(
      'cm-prio-container',
      `${cmMetrics.strategy_label} — Priority Confusion Matrix`,
      appState.status.priorities,
      cmMetrics.priority_confusion_matrix,
    );
  }

  // Page 5 Download Links & Predictions Table
  const modeSlug = evalData.is_demo ? 'demo' : 'live';
  document.getElementById('download-summary-link').href = `/api/download?type=summary&mode=${modeSlug}`;
  document.getElementById('download-preds-link').href = `/api/download?type=predictions&mode=${modeSlug}`;
  document.getElementById('results-meta-line').textContent =
    `Mode: ${evalData.mode_label} | Complaints: ${evalData.evaluated_count} | Seed: ${evalData.random_seed}`;

  renderReportPanel(appState.activeReportTab);

  const predRows = (evalData.predictions || []).map((p) =>
    el(
      'tr',
      {},
      el('td', { text: p.complaint_id }),
      el('td', { text: p.strategy_label }),
      el('td', { text: p.api_success ? 'Yes' : `No (${p.error_type})` }),
      el('td', { text: p.actual_department }),
      el('td', { text: p.predicted_department }),
      el('td', { text: p.actual_priority }),
      el('td', { text: p.predicted_priority }),
      el('td', { text: `${Number(p.latency_seconds ?? 0).toFixed(4)}s` }),
    ),
  );
  document.getElementById('preds-tbody').replaceChildren(...predRows);
}

async function handleEvalSubmit(event) {
  event.preventDefault();
  const runBtn = document.getElementById('run-eval-btn');
  const statusEl = document.getElementById('eval-status');
  runBtn.disabled = true;
  statusEl.textContent = 'Running 3-strategy evaluation on shared split...';

  try {
    const payload = await fetchJson('/api/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        dataset_source: document.getElementById('eval-dataset').value,
        random_seed: Number.parseInt(document.getElementById('eval-seed').value || '42', 10),
        test_size: Number.parseFloat(document.getElementById('eval-split').value),
        max_records: Number.parseInt(document.getElementById('eval-max').value || '0', 10),
        mode: document.getElementById('mode-select').value,
        model: document.getElementById('model-select').value,
      }),
    });
    renderEvaluationViews(payload);
    statusEl.textContent = `Completed evaluation on ${payload.evaluated_count} complaints.`;
  } catch (err) {
    statusEl.textContent = `Evaluation failed: ${err.message}`;
  } finally {
    runBtn.disabled = false;
  }
}

// ---------------------------------------------------------
// Page 4: Dataset Explorer & Record Modal
// ---------------------------------------------------------
function getFilteredRecords() {
  if (!appState.dataset) return [];
  const q = document.getElementById('filter-search').value.trim().toLowerCase();
  const dept = document.getElementById('filter-dept').value;
  const prio = document.getElementById('filter-prio').value;

  return appState.dataset.records.filter((r) => {
    if (dept && r.actual_department !== dept) return false;
    if (prio && r.actual_priority !== prio) return false;
    if (q) {
      const hay = `${r.complaint_id} ${r.complaint_text} ${r.actual_location} ${r.actual_reference_number}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function openRecordModal(record) {
  const dialog = document.getElementById('record-dialog');
  const dl = document.getElementById('dialog-details');
  document.getElementById('dialog-title').textContent = `Complaint ${record.complaint_id}`;

  dl.replaceChildren(
    el('dt', { text: 'Complaint Text' }),
    el('dd', { text: record.complaint_text }),
    el('dt', { text: 'Department' }),
    el('dd', { text: record.actual_department }),
    el('dt', { text: 'Priority' }),
    el('dd', {}, makePriorityBadge(record.actual_priority)),
    el('dt', { text: 'Location' }),
    el('dd', { text: record.actual_location }),
    el('dt', { text: 'Date' }),
    el('dd', { text: record.actual_date }),
    el('dt', { text: 'Reference #' }),
    el('dd', { text: record.actual_reference_number }),
  );
  dialog.showModal();
}

function renderExplorerTable() {
  const filtered = getFilteredRecords();
  const total = appState.dataset?.total_complaints ?? 0;
  document.getElementById('explorer-count').textContent = `Showing ${filtered.length} of ${total} records.`;

  const rows = filtered.map((r) => {
    const inspectBtn = el('button', {
      type: 'button',
      className: 'btn btn-secondary btn-sm',
      text: 'View',
      attrs: { type: 'button' },
    });
    inspectBtn.addEventListener('click', () => openRecordModal(r));

    return el(
      'tr',
      {},
      el('td', { text: r.complaint_id }),
      el('td', { text: r.actual_department }),
      el('td', {}, makePriorityBadge(r.actual_priority)),
      el('td', { text: r.actual_location }),
      el('td', { text: r.actual_date }),
      el('td', { text: r.actual_reference_number }),
      el('td', { text: r.complaint_text }),
      el('td', {}, inspectBtn),
    );
  });

  document.getElementById('explorer-tbody').replaceChildren(...rows);
}

function downloadFilteredCsv() {
  const filtered = getFilteredRecords();
  const cols = [
    'complaint_id',
    'complaint_text',
    'actual_department',
    'actual_priority',
    'actual_location',
    'actual_date',
    'actual_reference_number',
  ];
  const escapeCsv = (val) => `"${String(val ?? '').replaceAll('"', '""')}"`;
  const lines = [
    cols.join(','),
    ...filtered.map((row) => cols.map((c) => escapeCsv(row[c])).join(',')),
  ];
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = el('a', { attrs: { href: url, download: 'ambergate_filtered_complaints.csv' } });
  link.click();
  URL.revokeObjectURL(url);
}

// ---------------------------------------------------------
// Initial App Bootstrap
// ---------------------------------------------------------
async function initApp() {
  // Navigation listeners
  for (const btn of document.querySelectorAll('.nav-btn')) {
    btn.addEventListener('click', () => showPage(btn.dataset.page));
  }

  // Preset buttons
  for (const btn of document.querySelectorAll('.preset-btn')) {
    btn.addEventListener('click', () => {
      const textarea = document.getElementById('complaint-input');
      textarea.value = PRESET_COMPLAINTS[btn.dataset.preset] ?? '';
      textarea.removeAttribute('aria-invalid');
      document.getElementById('complaint-error').hidden = true;
    });
  }

  document.getElementById('complaint-input').addEventListener('input', (e) => {
    if (e.target.value.trim()) {
      e.target.removeAttribute('aria-invalid');
      document.getElementById('complaint-error').hidden = true;
    }
  });

  document.getElementById('mode-select').addEventListener('change', updateModeUI);
  document.getElementById('model-select').addEventListener('change', updateModeUI);
  document.getElementById('analyze-form').addEventListener('submit', handleAnalyzeSubmit);
  document.getElementById('eval-form').addEventListener('submit', handleEvalSubmit);
  document.getElementById('filter-search').addEventListener('input', renderExplorerTable);
  document.getElementById('filter-dept').addEventListener('change', renderExplorerTable);
  document.getElementById('filter-prio').addEventListener('change', renderExplorerTable);
  document.getElementById('download-filtered-btn').addEventListener('click', downloadFilteredCsv);

  document.getElementById('cm-strategy-select').addEventListener('change', () => {
    if (appState.evaluation) renderEvaluationViews(appState.evaluation);
  });

  // Tablist on Page 5 (click + Left/Right arrow keyboard navigation)
  const tabs = Array.from(document.querySelectorAll('#report-tablist [role="tab"]'));
  const activateTab = (tab) => {
    appState.activeReportTab = tab.dataset.strategy;
    for (const t of tabs) {
      t.setAttribute('aria-selected', String(t === tab));
      t.tabIndex = t === tab ? 0 : -1;
    }
    renderReportPanel(appState.activeReportTab);
  };
  tabs.forEach((tab, idx) => {
    tab.tabIndex = idx === 0 ? 0 : -1;
    tab.addEventListener('click', () => activateTab(tab));
    tab.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
      e.preventDefault();
      const nextIdx = e.key === 'ArrowRight' ? (idx + 1) % tabs.length : (idx - 1 + tabs.length) % tabs.length;
      tabs[nextIdx].focus();
      activateTab(tabs[nextIdx]);
    });
  });

  try {
    const [status, dataset] = await Promise.all([
      fetchJson('/api/status'),
      fetchJson('/api/dataset'),
    ]);
    appState.status = status;
    appState.dataset = dataset;

    // Populate mode & models
    const modeSelect = document.getElementById('mode-select');
    const liveOption = modeSelect.querySelector('option[value="live"]');
    if (status.has_api_key) {
      liveOption.disabled = false;
      liveOption.textContent = 'Live Gemini API';
      modeSelect.value = 'live';
    }

    const modelSelect = document.getElementById('model-select');
    modelSelect.replaceChildren(
      ...status.available_models.map((m) => el('option', { text: m, attrs: { value: m } })),
    );
    updateModeUI();

    // Populate strategy descriptions & department filter
    const descList = document.getElementById('strategy-descriptions-list');
    descList.replaceChildren(
      ...status.strategies.map((s) =>
        el('li', {}, el('strong', { text: `${s.label}: ` }), s.description),
      ),
    );

    const deptFilter = document.getElementById('filter-dept');
    for (const d of status.departments) {
      deptFilter.append(el('option', { text: d, attrs: { value: d } }));
    }

    renderDashboard(dataset);
    renderExplorerTable();

    if (status.saved_evaluation) {
      renderEvaluationViews(status.saved_evaluation);
    } else {
      document.getElementById('results-empty-notice').hidden = false;
    }
  } catch (err) {
    const banner = document.getElementById('global-banner');
    banner.className = 'banner banner-error';
    banner.textContent = `Unable to load initial data from Python backend: ${err.message}`;
    banner.hidden = false;
  }
}

document.addEventListener('DOMContentLoaded', initApp);
