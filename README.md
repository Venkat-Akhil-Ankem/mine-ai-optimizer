# ⛏️ Mine Production AI Optimizer

> **A GenAI-powered Operations Research tool** that combines Large Language Models (LLMs) with classical optimization (Linear Programming) to solve open-pit mine production scheduling problems through natural language.

---

## 🌟 Project Overview

This project bridges two powerful domains:

| Domain | Technology | Role |
|---|---|---|
| **Generative AI** | Anthropic Claude API | Interprets natural language, explains solutions |
| **Operations Research** | PuLP (LP Solver) | Finds mathematically optimal production schedules |
| **Web Interface** | Flask + HTML/CSS/JS | Interactive front-end for non-technical users |

The core idea: **you describe your mine scheduling problem in plain English**, and the system uses an LLM to parse your intent, formulates a Linear Program, solves it, and returns an optimized production schedule — with a plain-English explanation of the results.

---

## 🎯 What Problem Does It Solve?

Open-pit mine planning involves deciding:
- Which ore **blocks** to extract in which **time period**
- Subject to constraints: equipment capacity, pit slope stability, and ore grade targets
- Goal: **maximize Net Present Value (NPV)** of extracted ore

This is a classic **integer/linear programming problem** (related to the [MineLib benchmark library](https://mansci-web.uai.cl/minelib/)). This project demonstrates how GenAI can make OR tools accessible via natural language interfaces.

---

## 🏗️ Project Structure

```
mine-ai-optimizer/
│
├── src/
│   ├── optimizer.py        # LP model: mine block scheduling (PuLP)
│   ├── ai_interface.py     # Claude API integration & prompt engineering
│   ├── data_generator.py   # Synthetic mine block data generator
│   └── app.py              # Flask web application
│
├── data/
│   ├── sample_blocks.json  # Sample mine block dataset
│   └── sample_scenario.json
│
├── notebooks/
│   └── exploration.ipynb   # Jupyter notebook walkthrough
│
├── tests/
│   ├── test_optimizer.py   # Unit tests for LP solver
│   └── test_ai_interface.py
│
├── docs/
│   └── architecture.md     # System design documentation
│
├── .github/
│   └── workflows/
│       └── ci.yml          # GitHub Actions CI pipeline
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/mine-ai-optimizer.git
cd mine-ai-optimizer

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and add your Anthropic API key:
# ANTHROPIC_API_KEY=sk-ant-...
```

Get a free API key at [console.anthropic.com](https://console.anthropic.com).

### 3. Run the Web App

```bash
python src/app.py
# Open http://localhost:5000
```

### 4. Or Use the CLI

```bash
python src/ai_interface.py
```

---

## 💡 How It Works — Full Flow

```
User types natural language query
        │
        ▼
┌─────────────────────┐
│   Claude LLM (AI)   │  ← Extracts: num_blocks, periods,
│   ai_interface.py   │    capacity, grade target, objective
└─────────┬───────────┘
          │  structured parameters (JSON)
          ▼
┌─────────────────────┐
│  LP Optimizer       │  ← Builds & solves Linear Program
│  optimizer.py       │    using PuLP + CBC solver
└─────────┬───────────┘
          │  optimal schedule + NPV
          ▼
┌─────────────────────┐
│   Claude LLM (AI)   │  ← Converts solution into
│   (2nd API call)    │    plain-English explanation
└─────────┬───────────┘
          │
          ▼
     Results displayed
     (Web UI or CLI)
```

### Step-by-step:

1. **User Input**: You type something like *"I have 20 ore blocks over 3 periods. Max 8 blocks per period. Maximize NPV."*
2. **AI Parsing (LLM Call 1)**: The system sends your query to Claude with a structured prompt. Claude extracts parameters as JSON.
3. **Data Generation**: If no real data is provided, `data_generator.py` creates a realistic synthetic mine block dataset with grades, tonnages, and NPV values.
4. **LP Formulation**: `optimizer.py` builds a Linear Program:
   - **Decision variables**: x[i][t] = 1 if block i is mined in period t
   - **Objective**: Maximize Σ NPV[i] × discount[t] × x[i][t]
   - **Constraints**: Capacity per period, precedence (bench mining order), grade blending
5. **Solve**: PuLP calls the open-source CBC solver (included) to find the optimal solution.
6. **AI Explanation (LLM Call 2)**: Results are sent back to Claude, which writes a clear summary of what was scheduled and why.
7. **Display**: Results shown in the web UI with a schedule table and NPV breakdown.

---

## 🖥️ Web Interface

The Flask app provides:
- **Natural language input** box
- **Live optimization results** with schedule table
- **AI-generated explanation** of the solution
- **Sample scenarios** to try instantly

---

## 🧪 Example Queries to Try

```
"Schedule 15 blocks over 4 periods with max capacity 5 blocks/period"

"I have a small mine with 10 blocks. Run for 3 years, max 4 blocks per year. 
 Target ore grade above 1.5 g/t. Maximize NPV."

"Optimize a 25-block mine over 5 periods. Equipment capacity is 6 blocks/period."
```

---

## 🔬 Operations Research Concepts Demonstrated

| Concept | Implementation |
|---|---|
| **Linear Programming** | PuLP model with continuous relaxation |
| **Integer Programming** | Binary decision variables x[i][t] ∈ {0,1} |
| **NPV Discounting** | Time-value of money in objective function |
| **Precedence Constraints** | Block i must be mined before block i+n (bench order) |
| **Capacity Constraints** | Per-period extraction limits |
| **Grade Blending** | Minimum average ore grade constraints |

---

## 🤖 GenAI Concepts Demonstrated

| Concept | Implementation |
|---|---|
| **Prompt Engineering** | Structured prompts with JSON output format |
| **LLM as Parser** | Extracting structured data from natural language |
| **LLM as Explainer** | Converting numeric results to human language |
| **API Integration** | Anthropic Python SDK usage |
| **Error Handling** | Graceful fallback when LLM output is malformed |

---

## 📦 Tech Stack

- **Python 3.9+**
- **[Anthropic Python SDK](https://github.com/anthropic/anthropic-sdk-python)** — Claude API
- **[PuLP](https://coin-or.github.io/pulp/)** — Linear Programming
- **[Flask](https://flask.palletsprojects.com/)** — Web framework
- **[NumPy](https://numpy.org/)** — Numerical computing
- **[Pandas](https://pandas.pydata.org/)** — Data manipulation
- **pytest** — Testing

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 👤 Author

Built as a portfolio project demonstrating the integration of **Generative AI** with **Operations Research** optimization techniques.

---

*Inspired by the [MineLib open-pit mining benchmark library](https://mansci-web.uai.cl/minelib/) (Espinoza et al., 2013)*
