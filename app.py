import streamlit as st
import pandas as pd
import os
import json
import time
import traceback
from dotenv import load_dotenv
from openai import OpenAI

# ──────────────────────────────────────────────
# ENV  (local .env OR Streamlit Cloud secrets)
# ──────────────────────────────────────────────
load_dotenv()

def get_api_key():
    # Streamlit Cloud secrets take priority
    try:
        return st.secrets["OPENROUTER_API_KEY"]
    except Exception:
        return os.getenv("OPENROUTER_API_KEY", "")

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Agent AI System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────
# STYLES
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Syne:wght@400;600;700;800&display=swap');

:root {
    --bg:        #080c14;
    --surface:   #0e1520;
    --surface2:  #141d2e;
    --border:    #1c2a42;
    --border2:   #243450;
    --blue:      #3b82f6;
    --blue-dim:  #1e3a5f;
    --green:     #10b981;
    --green-dim: #064e3b;
    --red:       #ef4444;
    --red-dim:   #450a0a;
    --amber:     #f59e0b;
    --text:      #e2e8f0;
    --text-muted:#64748b;
    --text-soft: #94a3b8;
    --mono:      'IBM Plex Mono', monospace;
    --sans:      'Syne', sans-serif;
}

html, body, [class*="css"] { font-family: var(--sans); }

.stApp { background: var(--bg); color: var(--text); }
.main .block-container { padding-top: 1.5rem; max-width: 1280px; }

/* ── Hero ─────────────────────────────────── */
.hero {
    background: linear-gradient(135deg, #0d1f3c 0%, #0a1628 60%, #080c14 100%);
    border: 1px solid var(--border2);
    border-radius: 18px;
    padding: 2rem 2.5rem 1.75rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse 60% 80% at 85% 50%, rgba(59,130,246,.09) 0%, transparent 70%);
    pointer-events: none;
}
.hero-eyebrow {
    font-family: var(--mono);
    font-size: .7rem;
    color: var(--blue);
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: .6rem;
}
.hero-title {
    font-size: 2.1rem;
    font-weight: 800;
    color: #fff;
    margin: 0 0 .5rem;
    letter-spacing: -1px;
    line-height: 1.1;
}
.hero-sub {
    font-size: .88rem;
    color: var(--text-soft);
    margin: 0;
    max-width: 600px;
    line-height: 1.6;
}
.hero-pills {
    display: flex;
    gap: .5rem;
    margin-top: 1.2rem;
    flex-wrap: wrap;
}
.pill {
    font-family: var(--mono);
    font-size: .68rem;
    padding: 3px 10px;
    border-radius: 20px;
    border: 1px solid var(--border2);
    color: var(--text-soft);
    background: rgba(255,255,255,.03);
}

/* ── Section labels ───────────────────────── */
.sec-label {
    font-family: var(--mono);
    font-size: .68rem;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: var(--text-muted);
    display: flex;
    align-items: center;
    gap: .75rem;
    margin-bottom: 1rem;
}
.sec-label::after { content:''; flex:1; height:1px; background:var(--border); }

/* ── Agent cards ──────────────────────────── */
.agent-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    margin-bottom: .75rem;
    transition: border-color .25s, box-shadow .25s;
    position: relative;
    overflow: hidden;
}
.agent-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    border-radius: 3px 0 0 3px;
    background: var(--border2);
    transition: background .25s;
}
.agent-card.running { border-color: var(--blue); box-shadow: 0 0 22px rgba(59,130,246,.12); }
.agent-card.running::before { background: var(--blue); }
.agent-card.done    { border-color: var(--green); box-shadow: 0 0 12px rgba(16,185,129,.08); }
.agent-card.done::before { background: var(--green); }
.agent-card.error   { border-color: var(--red); }
.agent-card.error::before { background: var(--red); }

.agent-row { display:flex; align-items:center; gap:.6rem; margin-bottom:.25rem; }
.agent-icon { font-size:1.1rem; }
.agent-name { font-weight:700; font-size:.92rem; color:var(--text); flex:1; }
.badge {
    font-family: var(--mono);
    font-size: .65rem;
    font-weight: 600;
    padding: 2px 9px;
    border-radius: 20px;
}
.badge-wait   { background:var(--surface2); color:var(--text-muted); }
.badge-run    { background:var(--blue-dim); color:#60a5fa; }
.badge-done   { background:var(--green-dim); color:#34d399; }
.badge-err    { background:var(--red-dim); color:#f87171; }
.agent-desc { font-size:.78rem; color:var(--text-muted); padding-left:1.7rem; }
.agent-time {
    font-family:var(--mono);
    font-size:.68rem;
    color:var(--green);
    padding-left:1.7rem;
    margin-top:.2rem;
}

/* ── Log box ──────────────────────────────── */
.logbox {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    font-family: var(--mono);
    font-size: .76rem;
    line-height: 1.8;
}
.log-ok   { color: #34d399; }
.log-info { color: #60a5fa; }
.log-warn { color: #fbbf24; }
.log-err  { color: #f87171; }

/* ── Stat tiles ───────────────────────────── */
.stat-row { display:grid; grid-template-columns:repeat(4,1fr); gap:.75rem; margin-bottom:1.25rem; }
.stat-tile {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.1rem;
}
.stat-label { font-family:var(--mono); font-size:.65rem; color:var(--text-muted); letter-spacing:1.5px; text-transform:uppercase; margin-bottom:.3rem; }
.stat-val   { font-family:var(--mono); font-size:1.55rem; font-weight:600; color:var(--text); }
.stat-sub   { font-size:.7rem; color:var(--text-muted); margin-top:.15rem; }

/* ── Analysis card ────────────────────────── */
.analysis-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.25rem;
}
.analysis-card-title {
    font-family: var(--mono);
    font-size: .7rem;
    letter-spacing: 2px;
    color: var(--blue);
    text-transform: uppercase;
    margin-bottom: .9rem;
}
.analysis-text { color:var(--text-soft); font-size:.88rem; line-height:1.8; white-space:pre-wrap; }

/* ── Final output ─────────────────────────── */
.final-wrap {
    background: linear-gradient(135deg, var(--blue-dim) 0%, var(--surface) 100%);
    border: 1px solid var(--border2);
    border-radius: 14px;
    padding: 1.75rem;
    margin-bottom: 1.25rem;
}
.fl { font-family:var(--mono); font-size:.65rem; color:#60a5fa; letter-spacing:2px; text-transform:uppercase; margin-bottom:.35rem; margin-top:1.1rem; }
.fl:first-child { margin-top:0; }
.fv { color:var(--text-soft); font-size:.88rem; line-height:1.65; margin:0; }
.insight-item { border-left:2px solid var(--blue); padding-left:.8rem; margin:.4rem 0; font-size:.86rem; color:var(--text-soft); }
.issue-item   { border-left:2px solid var(--red);  padding-left:.8rem; margin:.4rem 0; font-size:.86rem; color:#fca5a5; }
.rec-item     { border-left:2px solid var(--green); padding-left:.8rem; margin:.4rem 0; font-size:.86rem; color:#86efac; }
.decision-box {
    background: rgba(59,130,246,.1);
    border: 1px solid var(--blue);
    border-radius: 8px;
    padding: .7rem 1rem;
    font-size:.9rem;
    font-weight:600;
    color:#93c5fd;
    margin-top:.4rem;
}
.conf-badge {
    display:inline-block;
    font-family:var(--mono);
    font-size:.7rem;
    padding:3px 10px;
    border-radius:20px;
    margin-top:.4rem;
}
.conf-high   { background:var(--green-dim); color:#34d399; }
.conf-medium { background:#431407; color:#fbbf24; }
.conf-low    { background:var(--red-dim);   color:#f87171; }

/* ── Progress bar ─────────────────────────── */
.prog-wrap { background:var(--surface2); border-radius:20px; height:4px; margin:.5rem 0 1rem; overflow:hidden; }
.prog-bar  { height:100%; border-radius:20px; background:linear-gradient(90deg,var(--blue),var(--green)); transition:width .4s ease; }

/* ── Streamlit widget overrides ───────────── */
.stTextArea textarea {
    background: var(--surface) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: var(--sans) !important;
    font-size: .9rem !important;
}
.stTextArea textarea:focus {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 2px rgba(59,130,246,.18) !important;
}
.stButton > button {
    background: linear-gradient(135deg,#2563eb,#1d4ed8) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: var(--sans) !important;
    font-weight: 700 !important;
    font-size: .9rem !important;
    letter-spacing: .5px !important;
    padding: .55rem 1.8rem !important;
    transition: all .2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg,#1d4ed8,#1e40af) !important;
    box-shadow: 0 4px 24px rgba(37,99,235,.4) !important;
    transform: translateY(-1px) !important;
}
[data-testid="stSidebar"] { background: #090d18 !important; border-right: 1px solid var(--border); }
div[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; }
.stFileUploader { background: var(--surface) !important; border: 1px dashed var(--border2) !important; border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
MODELS = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "mistralai/mistral-7b-instruct:free",
    "google/gemma-3-12b-it:free",
    "deepseek/deepseek-r1:free",
    "qwen/qwen2.5-72b-instruct:free",
]

MAX_RETRIES   = 2          # retries per model before moving on
RETRY_DELAY   = 1.5        # seconds between retries (exponential x2)
MAX_ROWS_SEND = 200        # max rows passed to LLM context

# ──────────────────────────────────────────────
# LLM CALLER  —  retries + full fallback chain
# ──────────────────────────────────────────────
def call_llm(prompt: str, system: str = "", max_tokens: int = 2000) -> tuple[str, str, list]:
    """
    Returns (response_text, model_used, error_log).
    Tries each model up to MAX_RETRIES times with exponential backoff.
    """
    api_key = get_api_key()
    if not api_key:
        return "", "none", ["No API key found"]

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    error_log = []

    for model in MODELS:
        delay = RETRY_DELAY
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=0.3,
                )
                text = resp.choices[0].message.content or ""
                if text.strip():
                    return text, model, error_log
                # Empty response — retry
                error_log.append(f"{model} attempt {attempt}: empty response")

            except Exception as e:
                err = str(e)
                error_log.append(f"{model} attempt {attempt}: {err[:120]}")
                # Only retry on rate-limit / server errors
                if any(code in err for code in ["429", "500", "502", "503", "rate"]):
                    if attempt < MAX_RETRIES:
                        time.sleep(delay)
                        delay *= 2
                    continue
                # Hard error (auth, bad request) — skip model entirely
                break

    return "", "none", error_log


# ──────────────────────────────────────────────
# AGENT 1 — DATA AGENT
# ──────────────────────────────────────────────
class DataAgent:
    def run(self, df: pd.DataFrame, task: str) -> dict:
        t0 = time.time()
        try:
            original_rows = len(df)

            # Validation
            if df.empty:
                return self._err("Uploaded CSV is empty.", t0)
            if len(df.columns) < 2:
                return self._err("CSV needs at least 2 columns.", t0)

            # Clean
            cleaned = df.dropna()
            if cleaned.empty:
                cleaned = df.fillna(0)   # fallback: fill nulls with 0

            dropped = original_rows - len(cleaned)

            num_cols  = cleaned.select_dtypes(include="number").columns.tolist()
            text_cols = cleaned.select_dtypes(exclude="number").columns.tolist()

            if not num_cols:
                return self._err("No numeric columns found. The Data Agent needs numbers to analyze.", t0)

            # Per-column stats
            stats = {}
            for col in num_cols:
                s = cleaned[col]
                stats[col] = {
                    "sum":    round(float(s.sum()), 2),
                    "mean":   round(float(s.mean()), 2),
                    "median": round(float(s.median()), 2),
                    "max":    round(float(s.max()), 2),
                    "min":    round(float(s.min()), 2),
                    "std":    round(float(s.std()), 2),
                }

            # Categorical breakdowns (top 5 per text col)
            breakdowns = {}
            for col in text_cols[:3]:   # limit to first 3 text cols
                vc = cleaned[col].value_counts().head(5)
                breakdowns[col] = vc.to_dict()

            # Correlations (if multiple numeric cols)
            correlations = {}
            if len(num_cols) >= 2:
                corr_df = cleaned[num_cols].corr().round(3)
                correlations = corr_df.to_dict()

            # Send a sample to LLM (cap rows to save tokens)
            sample = cleaned.head(MAX_ROWS_SEND).to_dict(orient="records")

            return {
                "status": "success",
                "task": task,
                "original_rows": original_rows,
                "cleaned_rows": len(cleaned),
                "dropped_rows": dropped,
                "columns": list(cleaned.columns),
                "numeric_columns": num_cols,
                "text_columns": text_cols,
                "statistics": stats,
                "category_breakdowns": breakdowns,
                "correlations": correlations,
                "data_sample": sample,
                "elapsed": round(time.time() - t0, 2),
            }

        except Exception:
            return self._err(traceback.format_exc(), t0)

    @staticmethod
    def _err(msg, t0):
        return {"status": "error", "error": msg, "elapsed": round(time.time() - t0, 2)}


# ──────────────────────────────────────────────
# AGENT 2 — REASONING AGENT
# ──────────────────────────────────────────────
class ReasoningAgent:
    SYSTEM = """You are a senior data analyst and business strategist with 15 years of experience.
Your job is to analyze data summaries and produce clear, specific, actionable insights.
- Always reference actual numbers and column names from the data
- Be concise but thorough
- Identify what is working, what is not, and what should change
- Do NOT use vague language like "seems" or "might" — be definitive"""

    def run(self, data: dict, task: str) -> dict:
        t0 = time.time()

        # Build a focused summary to avoid token bloat
        summary = {
            "task": data["task"],
            "rows_analyzed": data["cleaned_rows"],
            "columns": data["columns"],
            "statistics": data["statistics"],
            "category_breakdowns": data.get("category_breakdowns", {}),
            "top_correlations": self._top_correlations(data.get("correlations", {})),
        }

        prompt = f"""Analyze this dataset for the following task:
TASK: {task}

DATA SUMMARY:
{json.dumps(summary, indent=2)}

Provide your analysis in these exact sections:
## 1. Performance Overview
## 2. Key Trends & Patterns
## 3. Issues & Risks
## 4. Opportunities
## 5. Recommendations (be specific — list at least 3)
"""
        text, model, errors = call_llm(prompt, system=self.SYSTEM, max_tokens=2500)

        if not text:
            return {
                "status": "error",
                "error": f"All models failed. Errors: {errors}",
                "elapsed": round(time.time() - t0, 2)
            }

        return {
            "status": "success",
            "analysis": text,
            "model": model,
            "llm_errors": errors,
            "elapsed": round(time.time() - t0, 2),
        }

    @staticmethod
    def _top_correlations(corr: dict, threshold=0.5) -> list:
        """Extract strong correlations to highlight."""
        seen, result = set(), []
        for col_a, others in corr.items():
            for col_b, val in others.items():
                if col_a == col_b:
                    continue
                key = tuple(sorted([col_a, col_b]))
                if key not in seen and abs(val) >= threshold:
                    seen.add(key)
                    result.append({"pair": f"{col_a} ↔ {col_b}", "r": val})
        return sorted(result, key=lambda x: abs(x["r"]), reverse=True)[:5]


# ──────────────────────────────────────────────
# AGENT 3 — OUTPUT AGENT
# ──────────────────────────────────────────────
class OutputAgent:
    SYSTEM = """You are a structured-output formatter.
Convert analysis into clean JSON only.
RULES:
- Return ONLY raw JSON — no markdown, no backticks, no explanation, no preamble
- Every field must have a value — never leave anything null or empty
- key_insights, issues_identified, recommendations must each be a list of strings"""

    def run(self, reasoning: str, task: str) -> dict:
        t0 = time.time()

        prompt = f"""Convert this analysis to JSON.
ORIGINAL TASK: {task}

ANALYSIS:
{reasoning}

Return ONLY this exact JSON (no markdown, no backticks):
{{
  "task_summary": "one sentence describing what was analyzed",
  "key_insights": ["insight with specific number/fact", "insight 2", "insight 3"],
  "issues_identified": ["specific issue 1", "specific issue 2"],
  "recommendations": ["specific action 1", "specific action 2", "specific action 3"],
  "final_decision": "one clear, decisive action to take immediately",
  "confidence_level": "High"
}}"""

        text, model, errors = call_llm(prompt, system=self.SYSTEM, max_tokens=1200)

        if not text:
            return {
                "status": "error",
                "error": f"All models failed. Errors: {errors}",
                "elapsed": round(time.time() - t0, 2)
            }

        parsed, parse_err = self._parse(text)
        if parsed is None:
            # Fallback: try to extract JSON from messy output
            parsed, parse_err = self._extract_json(text)

        if parsed is None:
            return {
                "status": "error",
                "error": f"JSON parse failed: {parse_err}",
                "raw": text,
                "elapsed": round(time.time() - t0, 2)
            }

        return {
            "status": "success",
            "output": parsed,
            "model": model,
            "llm_errors": errors,
            "elapsed": round(time.time() - t0, 2)
        }

    @staticmethod
    def _parse(text: str):
        try:
            return json.loads(text.strip()), None
        except Exception as e:
            return None, str(e)

    @staticmethod
    def _extract_json(text: str):
        """Strip markdown fences and try again."""
        try:
            cleaned = text.strip()
            # Remove ```json ... ``` or ``` ... ```
            if "```" in cleaned:
                parts = cleaned.split("```")
                for p in parts:
                    p = p.strip()
                    if p.startswith("json"):
                        p = p[4:].strip()
                    if p.startswith("{"):
                        return json.loads(p), None
            # Try finding JSON object manually
            start = cleaned.find("{")
            end   = cleaned.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(cleaned[start:end]), None
        except Exception as e:
            return None, str(e)
        return None, "No JSON object found"


# ──────────────────────────────────────────────
# AI GATEWAY (ORCHESTRATOR)
# ──────────────────────────────────────────────
def ai_gateway(task: str, df: pd.DataFrame, cb: dict) -> dict:
    """
    Orchestrates the 3 agents sequentially.
    cb = callbacks dict with keys: set_agent_status, log
    """
    result = {
        "data":      None,
        "reasoning": None,
        "output":    None,
        "logs":      [],
        "success":   False,
    }

    def log(msg, kind="info"):
        result["logs"].append((kind, msg))
        cb.get("log", lambda m, k: None)(msg, kind)

    def set_status(agent_id, status, elapsed=None):
        cb.get("set_agent_status", lambda a, s, e: None)(agent_id, status, elapsed)

    # ── Agent 1 ──────────────────────────────
    set_status(1, "running")
    log("Data Agent started — loading and cleaning CSV...")

    data_result = DataAgent().run(df, task)
    result["data"] = data_result

    if data_result["status"] == "error":
        log(f"Data Agent failed: {data_result['error']}", "err")
        set_status(1, "error")
        return result

    set_status(1, "done", data_result["elapsed"])
    log(f"Data Agent done — {data_result['cleaned_rows']} rows × {len(data_result['columns'])} cols "
        f"| dropped {data_result['dropped_rows']} null rows "
        f"| {len(data_result['numeric_columns'])} numeric cols "
        f"({data_result['elapsed']}s)", "ok")

    # ── Agent 2 ──────────────────────────────
    set_status(2, "running")
    log("Reasoning Agent started — sending to LLM for analysis...")

    reasoning_result = ReasoningAgent().run(data_result, task)
    result["reasoning"] = reasoning_result

    if reasoning_result["status"] == "error":
        log(f"Reasoning Agent failed: {reasoning_result['error']}", "err")
        set_status(2, "error")
        return result

    if reasoning_result.get("llm_errors"):
        for e in reasoning_result["llm_errors"]:
            log(f"  ↳ fallback: {e}", "warn")

    set_status(2, "done", reasoning_result["elapsed"])
    log(f"Reasoning Agent done — analysis via [{reasoning_result['model']}] ({reasoning_result['elapsed']}s)", "ok")

    # ── Agent 3 ──────────────────────────────
    set_status(3, "running")
    log("Output Agent started — structuring final JSON...")

    output_result = OutputAgent().run(reasoning_result["analysis"], task)
    result["output"] = output_result

    if output_result["status"] == "error":
        log(f"Output Agent failed: {output_result['error']}", "err")
        set_status(3, "error")
        return result

    set_status(3, "done", output_result["elapsed"])
    log(f"Output Agent done — structured output ready ({output_result['elapsed']}s)", "ok")

    total = round(
        data_result["elapsed"] + reasoning_result["elapsed"] + output_result["elapsed"], 2
    )
    log(f"All agents completed — total time: {total}s", "ok")
    result["success"] = True
    return result


# ──────────────────────────────────────────────
# UI HELPERS
# ──────────────────────────────────────────────
def agent_card_html(icon, name, desc, status="wait", elapsed=None):
    badge_map = {
        "wait":    ("badge-wait",  "Waiting"),
        "running": ("badge-run",   "Running…"),
        "done":    ("badge-done",  "✓ Done"),
        "error":   ("badge-err",   "✗ Error"),
    }
    badge_cls, badge_txt = badge_map.get(status, badge_map["wait"])
    elapsed_html = f'<div class="agent-time">⏱ {elapsed}s</div>' if elapsed else ""
    return f"""
<div class="agent-card {status if status != 'wait' else ''}">
  <div class="agent-row">
    <span class="agent-icon">{icon}</span>
    <span class="agent-name">{name}</span>
    <span class="badge {badge_cls}">{badge_txt}</span>
  </div>
  <div class="agent-desc">{desc}</div>
  {elapsed_html}
</div>"""


def render_logs(logs):
    cls_map = {"ok": "log-ok", "info": "log-info", "warn": "log-warn", "err": "log-err"}
    prefix  = {"ok": "✔", "info": "›", "warn": "⚠", "err": "✖"}
    lines = "".join(
        f'<div class="{cls_map.get(k,"log-info")}">{prefix.get(k,"›")} {m}</div>'
        for k, m in logs
    )
    return f'<div class="logbox">{lines}</div>'


def progress_bar(pct):
    return f'<div class="prog-wrap"><div class="prog-bar" style="width:{pct}%"></div></div>'


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
api_key = get_api_key()

with st.sidebar:
    st.markdown("### ⚡ Multi-Agent System")
    st.markdown("---")
    st.markdown("""
<div style="font-family:'IBM Plex Mono',monospace;font-size:.75rem;color:#64748b;line-height:2">
User Request<br>
&nbsp;&nbsp;&nbsp;&nbsp;│<br>
┌───▼──────┐<br>
│ Gateway  │<br>
└───┬──────┘<br>
&nbsp;&nbsp;&nbsp;&nbsp;│<br>
┌───▼──────────┐<br>
│ Data Agent   │ CSV<br>
└───┬──────────┘<br>
&nbsp;&nbsp;&nbsp;&nbsp;│<br>
┌───▼──────────┐<br>
│ Reasoning    │ LLM<br>
└───┬──────────┘<br>
&nbsp;&nbsp;&nbsp;&nbsp;│<br>
┌───▼──────────┐<br>
│ Output Agent │ JSON<br>
└──────────────┘<br>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Model Fallback Chain**")
    for i, m in enumerate(MODELS, 1):
        name = m.split("/")[1].split(":")[0]
        st.markdown(f"`{i}.` {name}")

    st.markdown("---")
    if api_key:
        st.success("✅ API Key loaded")
    else:
        st.error("❌ No API Key")
        st.code('OPENROUTER_API_KEY = "sk-or-..."', language="toml")
        st.caption("Add this in Streamlit Cloud → Settings → Secrets")

# ──────────────────────────────────────────────
# HERO
# ──────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-eyebrow">⚡ Autonomous AI Pipeline</div>
  <div class="hero-title">Multi-Agent AI System</div>
  <div class="hero-sub">Upload any CSV, describe what you want to know — three specialized AI agents
  collaborate step-by-step to deliver structured, actionable insights.</div>
  <div class="hero-pills">
    <span class="pill">Data Agent</span>
    <span class="pill">Reasoning Agent</span>
    <span class="pill">Output Agent</span>
    <span class="pill">Auto Model Fallback</span>
    <span class="pill">Retry Logic</span>
    <span class="pill">Structured JSON</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# LAYOUT
# ──────────────────────────────────────────────
col_input, col_agents = st.columns([1.3, 1], gap="large")

# ── Input panel ──────────────────────────────
with col_input:
    st.markdown('<div class="sec-label">📥 Input</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded:
        try:
            preview_df = pd.read_csv(uploaded)
            uploaded.seek(0)
            num = preview_df.select_dtypes(include="number").columns.tolist()
            txt = preview_df.select_dtypes(exclude="number").columns.tolist()
            st.markdown(f"""
<div style="background:var(--surface2);border:1px solid var(--border);border-radius:8px;
            padding:.75rem 1rem;margin:.5rem 0 1rem;font-size:.8rem;color:var(--text-soft)">
  📄 <b style="color:var(--text)">{uploaded.name}</b>
  &nbsp;·&nbsp; {len(preview_df)} rows &nbsp;·&nbsp; {len(preview_df.columns)} cols
  &nbsp;·&nbsp; {len(num)} numeric &nbsp;·&nbsp; {len(txt)} text
</div>""", unsafe_allow_html=True)
            with st.expander("👁 Preview (first 5 rows)"):
                st.dataframe(preview_df.head(5), use_container_width=True)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            uploaded = None

    task = st.text_area(
        "What do you want to analyze?",
        placeholder="e.g.  Analyze sales by region and recommend where to focus efforts in Q3",
        height=110,
    )

    run_col, hint_col = st.columns([1, 1.8])
    with run_col:
        run = st.button("▶ Run Agents", use_container_width=True)
    with hint_col:
        if not api_key:
            st.markdown('<p style="color:#f87171;font-size:.78rem;margin-top:.6rem">⚠ API key missing</p>', unsafe_allow_html=True)
        elif not uploaded:
            st.markdown('<p style="color:#64748b;font-size:.78rem;margin-top:.6rem">← upload a CSV to start</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p style="color:#34d399;font-size:.78rem;margin-top:.6rem">✓ Ready to run</p>', unsafe_allow_html=True)

# ── Agent status panel ────────────────────────
with col_agents:
    st.markdown('<div class="sec-label">⚙️ Agent Status</div>', unsafe_allow_html=True)

    ph1 = st.empty()
    ph2 = st.empty()
    ph3 = st.empty()
    prog_ph = st.empty()

    agent_states = {1: ("wait", None), 2: ("wait", None), 3: ("wait", None)}

    def render_agents():
        ph1.markdown(agent_card_html("🗄️", "Data Agent",      "Load · validate · clean · summarize CSV",           *agent_states[1]), unsafe_allow_html=True)
        ph2.markdown(agent_card_html("🧠", "Reasoning Agent", "LLM analysis — trends, risks, opportunities",       *agent_states[2]), unsafe_allow_html=True)
        ph3.markdown(agent_card_html("📦", "Output Agent",    "Format structured JSON with insights & decisions",  *agent_states[3]), unsafe_allow_html=True)

    render_agents()

# ──────────────────────────────────────────────
# RUN PIPELINE
# ──────────────────────────────────────────────
if run:
    # Guards
    if not api_key:
        st.error("❌ OpenRouter API key not found. Add it in Streamlit Cloud → Settings → Secrets.")
        st.stop()
    if not uploaded:
        st.warning("⚠️ Please upload a CSV file.")
        st.stop()
    if not task.strip():
        st.warning("⚠️ Please describe your analysis task.")
        st.stop()

    try:
        uploaded.seek(0)
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.stop()

    # Live log placeholder
    log_ph = st.empty()
    live_logs = []

    def set_status(agent_id, status, elapsed=None):
        agent_states[agent_id] = (status, elapsed)
        pct = {1: 33, 2: 66, 3: 100}.get(agent_id, 0) if status == "done" else \
              {1: 10, 2: 40, 3: 75}.get(agent_id, 0)
        render_agents()
        prog_ph.markdown(progress_bar(pct), unsafe_allow_html=True)

    def on_log(msg, kind):
        live_logs.append((kind, msg))
        log_ph.markdown(render_logs(live_logs), unsafe_allow_html=True)

    callbacks = {"set_agent_status": set_status, "log": on_log}

    prog_ph.markdown(progress_bar(5), unsafe_allow_html=True)

    with st.spinner(""):
        result = ai_gateway(task, df, callbacks)

    prog_ph.markdown(progress_bar(100 if result["success"] else 50), unsafe_allow_html=True)

    # ── Results ───────────────────────────────
    if not result["success"]:
        st.error("Pipeline did not complete. Check the logs above for details.")

    # Data Agent output
    data = result.get("data")
    if data and data["status"] == "success":
        st.markdown('<div class="sec-label" style="margin-top:2rem">🗄️ Data Agent Output</div>', unsafe_allow_html=True)

        stats = data["statistics"]
        primary_col = data["numeric_columns"][0] if data["numeric_columns"] else None
        ps = stats.get(primary_col, {}) if primary_col else {}

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows Cleaned",   data["cleaned_rows"])
        c2.metric("Columns",        len(data["columns"]))
        c3.metric("Dropped Rows",   data["dropped_rows"])
        c4.metric("Numeric Cols",   len(data["numeric_columns"]))

        if ps:
            c1b, c2b, c3b, c4b = st.columns(4)
            c1b.metric(f"{primary_col} — Sum",    f"{ps.get('sum','—'):,}")
            c2b.metric(f"{primary_col} — Mean",   f"{ps.get('mean','—'):,}")
            c3b.metric(f"{primary_col} — Max",    f"{ps.get('max','—'):,}")
            c4b.metric(f"{primary_col} — Std Dev",f"{ps.get('std','—'):,}")

        col_s, col_b = st.columns(2)
        with col_s:
            with st.expander("📊 Full Statistics"):
                st.json(data["statistics"])
        with col_b:
            if data.get("category_breakdowns"):
                with st.expander("🏷️ Category Breakdowns"):
                    st.json(data["category_breakdowns"])

    # Reasoning Agent output
    reasoning = result.get("reasoning")
    if reasoning and reasoning["status"] == "success":
        st.markdown('<div class="sec-label" style="margin-top:1.5rem">🧠 Reasoning Agent Output</div>', unsafe_allow_html=True)
        with st.expander(f"View full analysis  ·  model: `{reasoning['model']}`  ·  {reasoning['elapsed']}s", expanded=True):
            st.markdown(f'<div class="analysis-text">{reasoning["analysis"]}</div>', unsafe_allow_html=True)

    # Final structured output
    output = result.get("output")
    if output and output["status"] == "success":
        parsed = output["output"]
        st.markdown('<div class="sec-label" style="margin-top:1.5rem">📦 Final Structured Output</div>', unsafe_allow_html=True)

        # Render nicely
        html = '<div class="final-wrap">'

        if "task_summary" in parsed:
            html += f'<div class="fl">Task Summary</div><p class="fv">{parsed["task_summary"]}</p>'

        if "key_insights" in parsed and parsed["key_insights"]:
            html += '<div class="fl">Key Insights</div>'
            for item in parsed["key_insights"]:
                html += f'<div class="insight-item">💡 {item}</div>'

        if "issues_identified" in parsed and parsed["issues_identified"]:
            html += '<div class="fl">Issues Identified</div>'
            for item in parsed["issues_identified"]:
                html += f'<div class="issue-item">⚠ {item}</div>'

        if "recommendations" in parsed and parsed["recommendations"]:
            html += '<div class="fl">Recommendations</div>'
            for item in parsed["recommendations"]:
                html += f'<div class="rec-item">✅ {item}</div>'

        if "final_decision" in parsed:
            html += f'<div class="fl">Final Decision</div><div class="decision-box">🎯 {parsed["final_decision"]}</div>'

        if "confidence_level" in parsed:
            c = parsed["confidence_level"]
            cls = {"High": "conf-high", "Medium": "conf-medium", "Low": "conf-low"}.get(c, "conf-medium")
            html += f'<div class="fl">Confidence</div><span class="conf-badge {cls}">{c}</span>'

        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

        # Download button
        json_bytes = json.dumps(parsed, indent=2).encode()
        st.download_button(
            "⬇ Download JSON Output",
            data=json_bytes,
            file_name="agent_output.json",
            mime="application/json",
        )

        with st.expander("🔍 Raw JSON"):
            st.json(parsed)

    elif output and output["status"] == "error":
        st.error(f"Output Agent error: {output['error']}")
        if "raw" in output:
            with st.expander("Raw LLM response"):
                st.text(output["raw"])