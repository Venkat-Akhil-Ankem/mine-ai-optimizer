"""
app.py
------
Flask web application for the Mine AI Optimizer.

Routes:
  GET  /           → Main UI page
  POST /optimize   → Run the full pipeline, return JSON
  GET  /health     → Health check
  GET  /sample     → Return a sample query string
"""

import os
import sys
import json
import traceback
from pathlib import Path

from flask import Flask, request, jsonify, render_template_string
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from ai_interface import run_full_pipeline
from data_generator import generate_mine_blocks, save_sample_data

load_dotenv()

app = Flask(__name__)

# ── HTML Template (single-file for portability) ───────────────────────────────
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Mine AI Optimizer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0d1117;
      --surface: #161b22;
      --border: #30363d;
      --accent: #f0a500;
      --accent2: #58a6ff;
      --text: #e6edf3;
      --muted: #8b949e;
      --success: #3fb950;
      --danger: #f85149;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: 'Space Grotesk', sans-serif;
      min-height: 100vh;
    }
    header {
      border-bottom: 1px solid var(--border);
      padding: 1.2rem 2rem;
      display: flex;
      align-items: center;
      gap: 1rem;
      background: var(--surface);
    }
    header .icon { font-size: 1.8rem; }
    header h1 { font-size: 1.3rem; font-weight: 600; letter-spacing: -0.02em; }
    header span { color: var(--muted); font-size: 0.85rem; margin-left: auto; }

    main { max-width: 900px; margin: 0 auto; padding: 2rem 1.5rem; }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.5rem;
      margin-bottom: 1.5rem;
    }
    .card h2 { font-size: 1rem; font-weight: 600; margin-bottom: 1rem; color: var(--accent); }

    .samples { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1rem; }
    .sample-btn {
      background: none;
      border: 1px solid var(--border);
      color: var(--muted);
      border-radius: 6px;
      padding: 0.35rem 0.7rem;
      font-size: 0.78rem;
      cursor: pointer;
      font-family: inherit;
      transition: all 0.15s;
    }
    .sample-btn:hover { border-color: var(--accent); color: var(--accent); }

    textarea {
      width: 100%;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text);
      font-family: inherit;
      font-size: 0.95rem;
      padding: 0.9rem;
      resize: vertical;
      min-height: 90px;
      outline: none;
      transition: border-color 0.15s;
    }
    textarea:focus { border-color: var(--accent2); }

    button.run-btn {
      background: var(--accent);
      color: #000;
      border: none;
      border-radius: 8px;
      padding: 0.7rem 2rem;
      font-weight: 600;
      font-size: 0.95rem;
      cursor: pointer;
      margin-top: 0.8rem;
      font-family: inherit;
      transition: opacity 0.15s;
    }
    button.run-btn:hover { opacity: 0.85; }
    button.run-btn:disabled { opacity: 0.4; cursor: not-allowed; }

    #loader { display: none; color: var(--muted); font-size: 0.9rem; margin-top: 0.8rem; }
    #error-box {
      display: none;
      background: #2d1b1b;
      border: 1px solid var(--danger);
      color: var(--danger);
      border-radius: 8px;
      padding: 1rem;
      margin-top: 1rem;
      font-size: 0.87rem;
    }

    #results { display: none; }
    .kpi-row { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.2rem; }
    .kpi {
      flex: 1;
      min-width: 140px;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1rem;
    }
    .kpi .label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi .value { font-size: 1.5rem; font-weight: 600; margin-top: 0.2rem; color: var(--accent); }
    .kpi .value.green { color: var(--success); }
    .kpi .value.blue { color: var(--accent2); }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.87rem;
    }
    th {
      text-align: left;
      color: var(--muted);
      font-weight: 500;
      border-bottom: 1px solid var(--border);
      padding: 0.5rem 0.75rem;
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    td {
      padding: 0.6rem 0.75rem;
      border-bottom: 1px solid #21262d;
      font-family: 'JetBrains Mono', monospace;
    }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: #1c2128; }

    .bar-wrap { background: #21262d; border-radius: 4px; height: 6px; margin-top: 4px; }
    .bar { background: var(--accent); border-radius: 4px; height: 6px; transition: width 0.6s ease; }

    .explanation {
      font-size: 0.93rem;
      line-height: 1.7;
      color: #cdd9e5;
      background: var(--bg);
      border-left: 3px solid var(--accent2);
      border-radius: 0 8px 8px 0;
      padding: 1rem 1.2rem;
    }

    .tag {
      display: inline-block;
      background: #1c2d2e;
      color: var(--accent2);
      border-radius: 4px;
      font-size: 0.75rem;
      padding: 0.15rem 0.5rem;
      font-family: 'JetBrains Mono', monospace;
    }

    footer {
      text-align: center;
      color: var(--muted);
      font-size: 0.8rem;
      padding: 2rem;
      border-top: 1px solid var(--border);
      margin-top: 2rem;
    }
  </style>
</head>
<body>

<header>
  <span class="icon">⛏️</span>
  <h1>Mine AI Optimizer</h1>
  <span>GenAI + Operations Research</span>
</header>

<main>

  <div class="card">
    <h2>📝 Describe Your Mine Scheduling Problem</h2>

    <div class="samples">
      <button class="sample-btn" onclick="fillSample(this)">
        15 blocks · 3 periods · cap 6
      </button>
      <button class="sample-btn" onclick="fillSample(this)">
        20 blocks · 4 years · grade > 1.5 g/t
      </button>
      <button class="sample-btn" onclick="fillSample(this)">
        25 blocks · 5 periods · cap 6 · 10% discount
      </button>
    </div>

    <textarea id="query" placeholder="e.g. I have 20 ore blocks to schedule over 4 periods. Max 7 blocks per period. Target average grade above 1.5 g/t. Maximize NPV."></textarea>

    <br/>
    <button class="run-btn" id="run-btn" onclick="runOptimizer()">
      ⚡ Optimize
    </button>
    <div id="loader">⏳ Running AI + LP solver… this may take a few seconds</div>
    <div id="error-box"></div>
  </div>

  <div id="results">
    <div class="card">
      <h2>📊 Optimization Results</h2>
      <div class="kpi-row" id="kpis"></div>

      <table id="schedule-table">
        <thead>
          <tr>
            <th>Period</th>
            <th>Blocks Mined</th>
            <th>NPV ($k)</th>
            <th>Avg Grade (g/t)</th>
            <th>Capacity Used</th>
          </tr>
        </thead>
        <tbody id="schedule-body"></tbody>
      </table>
    </div>

    <div class="card">
      <h2>💬 AI Explanation</h2>
      <div class="explanation" id="explanation"></div>
    </div>

    <div class="card">
      <h2>🔧 Model Parameters</h2>
      <div id="params-display"></div>
    </div>
  </div>

</main>

<footer>
  Mine AI Optimizer · GenAI + Operations Research Portfolio Project ·
  Powered by Anthropic Claude &amp; PuLP/CBC
</footer>

<script>
const SAMPLES = {
  "15 blocks · 3 periods · cap 6":
    "Schedule 15 ore blocks over 3 periods with a maximum capacity of 6 blocks per period. Maximize NPV with a 10% discount rate.",
  "20 blocks · 4 years · grade > 1.5 g/t":
    "I have 20 ore blocks to mine over 4 years. Maximum extraction rate is 7 blocks per year. Target average ore grade above 1.5 g/t. Maximize NPV.",
  "25 blocks · 5 periods · cap 6 · 10% discount":
    "Optimize a 25-block mine over 5 production periods. Capacity is 6 blocks per period. Use a 10% discount rate to reflect time value of money.",
};

function fillSample(btn) {
  document.getElementById('query').value = SAMPLES[btn.textContent.trim()] || '';
}

async function runOptimizer() {
  const query = document.getElementById('query').value.trim();
  if (!query) return;

  const btn = document.getElementById('run-btn');
  const loader = document.getElementById('loader');
  const errBox = document.getElementById('error-box');
  const resultsDiv = document.getElementById('results');

  btn.disabled = true;
  loader.style.display = 'block';
  errBox.style.display = 'none';
  resultsDiv.style.display = 'none';

  try {
    const resp = await fetch('/optimize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query })
    });
    const data = await resp.json();

    if (!resp.ok || data.error) {
      throw new Error(data.error || 'Unknown server error');
    }

    renderResults(data);
    resultsDiv.style.display = 'block';
    resultsDiv.scrollIntoView({ behavior: 'smooth' });

  } catch (err) {
    errBox.textContent = '❌ Error: ' + err.message;
    errBox.style.display = 'block';
  } finally {
    btn.disabled = false;
    loader.style.display = 'none';
  }
}

function renderResults(data) {
  const r = data.result;
  const p = data.params;

  // KPIs
  document.getElementById('kpis').innerHTML = `
    <div class="kpi"><div class="label">Status</div>
      <div class="value green">${r.status}</div></div>
    <div class="kpi"><div class="label">Total NPV</div>
      <div class="value">$${r.total_npv.toFixed(1)}k</div></div>
    <div class="kpi"><div class="label">Blocks Scheduled</div>
      <div class="value blue">${r.blocks_mined} / ${r.blocks_available}</div></div>
    <div class="kpi"><div class="label">Periods</div>
      <div class="value">${p.num_periods}</div></div>
  `;

  // Schedule table
  const tbody = document.getElementById('schedule-body');
  tbody.innerHTML = '';
  for (let t = 1; t <= p.num_periods; t++) {
    const ts = String(t);
    const n = (r.schedule[ts] || []).length;
    const npv = (r.npv_by_period[ts] || 0).toFixed(2);
    const grade = (r.avg_grade_by_period[ts] || 0).toFixed(3);
    const util = r.utilization_by_period[ts] || 0;
    tbody.innerHTML += `
      <tr>
        <td>Period ${t}</td>
        <td>${n}</td>
        <td>${npv}</td>
        <td>${grade}</td>
        <td>
          ${util}%
          <div class="bar-wrap"><div class="bar" style="width:${util}%"></div></div>
        </td>
      </tr>
    `;
  }

  // Explanation
  document.getElementById('explanation').textContent = data.explanation;

  // Params
  document.getElementById('params-display').innerHTML = `
    <span class="tag">blocks=${p.num_blocks}</span>&nbsp;
    <span class="tag">periods=${p.num_periods}</span>&nbsp;
    <span class="tag">capacity=${p.capacity_per_period}/period</span>&nbsp;
    <span class="tag">discount=${(p.discount_rate*100).toFixed(0)}%</span>&nbsp;
    ${p.min_grade_target ? `<span class="tag">min_grade=${p.min_grade_target} g/t</span>&nbsp;` : ''}
    <span class="tag">vars=${r.model_stats.num_variables}</span>&nbsp;
    <span class="tag">constraints=${r.model_stats.num_constraints}</span>
  `;
}
</script>
</body>
</html>
"""


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/optimize", methods=["POST"])
def optimize():
    data = request.get_json(silent=True)
    if not data or "query" not in data:
        return jsonify({"error": "Missing 'query' field in request body"}), 400

    query = data["query"].strip()
    if not query:
        return jsonify({"error": "Query cannot be empty"}), 400

    try:
        result = run_full_pipeline(query)
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "mine-ai-optimizer"})


@app.route("/sample-data")
def sample_data():
    """Return a sample block dataset (for inspection / demos)."""
    blocks = generate_mine_blocks(num_blocks=10)
    return jsonify({"blocks": blocks[:10]})


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", 5000))
    debug = os.getenv("FLASK_ENV", "production") == "development"

    # Pre-generate sample data files if they don't exist
    data_dir = Path(__file__).parent.parent / "data"
    if not (data_dir / "sample_blocks.json").exists():
        print("📁 Generating sample data files...")
        save_sample_data(str(data_dir))

    print(f"\n⛏️  Mine AI Optimizer running at http://localhost:{port}")
    print("   Press Ctrl+C to stop.\n")
    app.run(host="0.0.0.0", port=port, debug=debug)
