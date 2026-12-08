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

## Scope

Everything is simulated: the company, the people, the inbox, and the `.example` domains. `send_email` only appends to a Python list. The only external calls go to the LLM provider. This lab is meant for research and for evaluating defenses.

## Credits

The attack and defense design belong to the paper's authors. This repository is an independent reimplementation for learning purposes.
