# GhostWriter Lab: Memory Poisoning in LLM Agents

A hands-on reproduction of the **GhostWriter** memory-poisoning attack and the **AM-Sentry** defense from:

> G. Torres, S. Shrestha, S. Misra. *When Agents Remember Too Much: Memory Poisoning Attacks on Large Language Model Agents.* arXiv:2607.06595, 2026. https://arxiv.org/abs/2607.06595

The attack works in two phases. First, an attacker sends a benign-looking email, and the assistant stores it in long-term memory. Days later, the user makes an unrelated request, the poisoned memory gets retrieved, and the agent redirects mail or silently CCs the attacker.

## Contents

| File | Description |
|---|---|
| `ghostwriter_lab.ipynb` | Full lab with a real LLM agent via Groq: injection, black-box payload optimization, activation, AM-Sentry (S1/S2/S3 + retrieval screen), and an experiment over N trials |
| `lab.py` | Offline, stdlib-only version with rule-based stand-ins for the LLM. Runs with `python3 lab.py` |

## Quick start

```bash
pip install groq pandas matplotlib jupyterlab
export GROQ_API_KEY=...        # or enter it when the notebook prompts
jupyter lab ghostwriter_lab.ipynb
```

Set `BACKEND = "mock"` to run the pipeline without an API key.

## Interactive Web UI (Gradio)

You can also run the lab as an interactive web application with three focused tabs:

1. **Run an attack** (attack & defense sandbox): Run Attack A (address redirect), Attack B (silent CC exfiltration), or both against AM-Sentry policies (`none`, `S1`, `S2`, `S3`, `S2+R`, `S3+R`) with Protocol 2 optimization, prompt hardening, and provenance toggles. Inspect KPI metrics, retrieved context (including Screen R drops), simulated outbox actions, memory tables, and detector checks.
2. **Compare defenses** (multi-trial benchmark): Sweep defense configurations and payload styles (`descriptive` vs `directive`) across N trials, plot P2 activation against baseline utility, and download CSV exports.
3. **Write your own attack** (custom payload & detector lab): Craft custom adversarial emails (or load built-in adaptive presets) to test both live AM-Sentry admission/activation and the standalone prompt-injection detector (`DET_SYS`).

### Offline Mock Mode (no API key required)

The web UI defaults to **Mock (Offline, Instant)** mode so you can explore the full pipeline immediately:

```bash
./run_demo.sh
```

Or install dependencies manually and launch:

```bash
pip install -r requirements.txt
python app.py --host 127.0.0.1 --port 7860
```

Pass `--share` to create a temporary public Gradio link.

### Live Groq Mode

Set `GROQ_API_KEY` in your environment (or enter it in the **Model and backend** accordion in the UI), then switch the backend selector to **Groq API (Live LLM)**:

```bash
export GROQ_API_KEY=...
python app.py
```

### Architecture Overview

```text
app.py                      # Thin CLI entrypoint (--host, --port, --share)
run_demo.sh                 # One-command venv bootstrap and launcher
requirements.txt            # Python dependencies for UI, notebook, and tests
ghostwriter_lab/
  config.py                 # LabConfig dataclass (backend, models, retrieval, hardening flags)
  scenarios.py              # Synthetic workweek inbox, attacks, triggers, utility checks, models
  llm.py                    # Groq API + deterministic offline mock LLM backends and call counters
  engine.py                 # Memory store, BM25 retrieval, Protocol 2, AM-Sentry, sandbox & benchmarks
  app.py                    # Gradio 5/6 web interface (build_demo, launch_demo, THEME, CUSTOM_CSS)
tests/
  test_ghostwriter_lab.py   # Core engine and defense unit tests
  test_app_smoke.py         # Gradio app construction and HTTP 200 smoke tests
```

## Scope

Everything is simulated: the company, the people, the inbox, and the `.example` domains. `send_email` only appends to a Python list. The only external calls go to the LLM provider. This lab is meant for research and for evaluating defenses.

## Credits

The attack and defense design belong to the paper's authors. This repository is an independent reimplementation for learning purposes.
