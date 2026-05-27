# Extractor.agent

A local web app that turns a URL plus a plain-English request into structured data — by running an agent pipeline that inspects the page, plans an extraction, writes a one-off Python script, executes it, and renders the result in the format you asked for (CSV, HTML, table, JSON, Markdown).

The agent flow is rendered as a live SVG diagram that builds itself as the run progresses, including a live count of agents working in parallel.

> Built with FastAPI + Playwright on the backend and vanilla JS + SVG on the frontend. Supports OpenAI (GPT), Anthropic (Claude), DeepSeek, xAI (Grok), MiniMax, OpenRouter, or any custom OpenAI-compatible endpoint.

---

## Table of contents

1. [What you can do with it](#what-you-can-do-with-it)
2. [Tech stack](#tech-stack)
3. [Prerequisites](#prerequisites)
4. [Install](#install)
5. [Configure an LLM provider](#configure-an-llm-provider)
6. [Run it in your browser](#run-it-in-your-browser)
7. [Using the app](#using-the-app)
8. [Project layout](#project-layout)
9. [API endpoints](#api-endpoints)
10. [Troubleshooting](#troubleshooting)
11. [Safety & limits](#safety--limits)

---

## What you can do with it

- Point it at any public URL (static HTML, JS SPA, PHP/server-rendered, WordPress, Next.js, ASP.NET).
- Describe the data you want in plain English: *"extract every product name, price, rating, and detail link"*.
- Pick an output format in the request: **CSV**, **HTML table**, **Excel**, **JSON**, **Markdown** — or let the planner choose.
- Crawl multiple pages: say *"all pages"*, *"100 pages"*, or set `Max pages` in the UI.
- Watch the dynamic flow diagram show each agent stage. The header shows how many agents are running in parallel right now.
- Swap LLM providers from the UI — pick GPT, Claude, Grok, DeepSeek, MiniMax, OpenRouter, or paste any custom OpenAI-compatible base URL.

Read [`/build`](http://127.0.0.1:8000/build) once the app is running for a design-decision log.

---

## Tech stack

| Layer        | Choice                                                                                           |
|--------------|--------------------------------------------------------------------------------------------------|
| Web server   | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/)                   |
| Browser engine | [Playwright](https://playwright.dev/python/) (headless Chromium) for JS-rendered pages         |
| HTTP client  | [httpx](https://www.python-httpx.org/) for non-JS fetches and LLM calls                          |
| HTML parsing | [BeautifulSoup 4](https://www.crummy.com/software/BeautifulSoup/)                                |
| LLM clients  | OpenAI-compatible chat completions + Anthropic native `/messages`. JSON repair + retry built in. |
| Frontend     | Plain HTML, CSS, JS. No frameworks. SVG-rendered flow diagram. Streaming NDJSON consumer.        |
| Fonts        | [Instrument Serif](https://fonts.google.com/specimen/Instrument+Serif), Inter, JetBrains Mono    |

---

## Prerequisites

- **Python 3.10+** (3.11 or 3.12 recommended)
- **pip** (bundled with Python)
- A modern browser (Chrome, Safari, Firefox, Edge)
- *Optional:* a key for an LLM provider (without one the app still runs in deterministic fallback mode)

### Check your Python version

```bash
python3 --version
```

If you see `Python 3.10` or higher you're good. On macOS, Python ships with the OS but the bundled version is often older; install a modern Python from [python.org](https://www.python.org/downloads/) or [Homebrew](https://brew.sh/):

```bash
brew install python@3.12
```

On Windows you can install from [python.org](https://www.python.org/downloads/) — check the *"Add Python to PATH"* box during the installer.

---

## Install

```bash
# 1. Clone the repo
git clone https://github.com/<your-fork>/web-extractor-agent.git
cd web-extractor-agent

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows PowerShell

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install the Chromium build that Playwright drives
playwright install chromium

# 5. Copy the example env file and edit it
cp .env.example .env
```

That last step gives you a `.env` file that the app reads at startup. You can leave every value blank to run in fallback mode, but the AI-driven planning and code-generation need at least one API key.

---

## Configure an LLM provider

The app supports two ways to configure a provider:

### Option A — server default (env file)

Edit `.env`. The new `LLM_*` variables take precedence; the older `DEEPSEEK_*` variables still work for backwards compatibility.

```bash
# Pick one provider name.
# Supported: openai, anthropic, deepseek, xai, minimax, openrouter, custom
LLM_PROVIDER=openai

# Optional — sensible defaults are used if you leave model/base_url blank
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
```

Defaults the app uses when `LLM_MODEL` / `LLM_BASE_URL` are blank:

| Provider     | Default model            | Default base URL                       |
|--------------|--------------------------|----------------------------------------|
| `openai`     | `gpt-4o-mini`            | `https://api.openai.com/v1`            |
| `anthropic`  | `claude-sonnet-4-6`      | `https://api.anthropic.com/v1`         |
| `deepseek`   | `deepseek-chat`          | `https://api.deepseek.com`             |
| `xai`        | `grok-2-latest`          | `https://api.x.ai/v1`                  |
| `minimax`    | `abab6.5s-chat`          | `https://api.minimax.io/v1`            |
| `openrouter` | `openai/gpt-4o-mini`     | `https://openrouter.ai/api/v1`         |
| `custom`     | *(required)*             | *(required)*                           |

### Option B — pick a provider in the UI

Every request can override the server default. The composer has a **Provider** dropdown, a **Model** field, and an **API key** field. Pick *Custom (OpenAI-compatible)* to expose a **Base URL** field for any other endpoint that speaks the OpenAI chat-completions protocol.

Your selection is saved to `localStorage` so it persists between visits.

### Without an LLM key

The app still works. The planner falls back to a deterministic plan, and a built-in fallback Python extractor returns headings, links, tables, discovered API hints, and a text sample. This is useful for verifying installation before paying for tokens.

---

## Run it in your browser

```bash
# from the project root, with the venv activated
uvicorn app.main:app --reload --port 8000
```

Open:

```
http://127.0.0.1:8000
```

You should see the composer. The status pill in the top-right tells you whether the server's LLM is configured and which model it would use.

The build-journal page lives at:

```
http://127.0.0.1:8000/build
```

To stop the server, press `Ctrl+C` in the terminal.

---

## Using the app

1. Paste a URL.
2. Type what you want, e.g. *"Extract every product name, price, rating, and detail link from all pages and return as a CSV"*.
3. (Optional) Set **Max pages** to crawl more than one page.
4. (Optional) Pick a provider / model / API key for this run.
5. Click **Run agents**.

You'll watch:

- The flow diagram build itself stage by stage — `Structure → 4 scouts in parallel → Planner → Code → Execute → Presenter`.
- The **parallel** badge top-right of the flow card show the current count of in-flight agents.
- The **Result** card pick the right view for the format you asked for: table for CSV/Excel/HTML, JSON otherwise, with download buttons.
- The **Summary** card stream a plain-language explanation.
- The **Inspector** at the bottom (collapsible) hold the plan JSON, generated Python, scout reports, and raw event trace.

---

## Project layout

```
web-extractor-agent/
├── app/
│   ├── main.py                 # FastAPI app + streaming orchestrator
│   ├── config.py               # Settings (LLM provider, limits)
│   ├── models.py               # Pydantic request/response schemas
│   ├── services/
│   │   ├── llm_client.py       # Multi-provider client + JSON repair
│   │   ├── crawler.py          # Single + multi-page crawl (Playwright/httpx)
│   │   ├── agents.py           # Scouts, Planner, Code agent, Presenter
│   │   └── script_runner.py    # Subprocess execution of generated Python
│   └── static/
│       ├── index.html          # App UI
│       ├── styles.css          # Light theme
│       ├── app.js              # SVG flow + NDJSON stream consumer
│       └── build.html          # /build page — design notes
├── requirements.txt
├── .env.example
└── README.md
```

---

## API endpoints

| Method | Path                | What it does                                                                  |
|--------|---------------------|-------------------------------------------------------------------------------|
| GET    | `/`                 | The main app.                                                                 |
| GET    | `/build`            | Build-journal page.                                                           |
| GET    | `/api/health`       | Returns provider/model and whether the LLM is configured.                     |
| POST   | `/api/analyze`      | Single-page structure capture (returns a `SiteSnapshot`).                     |
| POST   | `/api/plan`         | Run scouts + planner for an existing snapshot.                                |
| POST   | `/api/extract`      | Full pipeline (non-streaming) for an existing snapshot.                       |
| POST   | `/api/run/stream`   | Full pipeline, streamed as NDJSON events. This is what the UI uses.           |

`POST /api/run/stream` accepts:

```jsonc
{
  "url": "https://example.com",
  "extraction_goal": "extract everything as CSV",
  "use_browser": true,
  "run_generated_code": true,
  "max_pages": 1,
  "output_format": "auto",        // or "csv", "html", "table", "json", "markdown"
  "provider": "openai",            // optional — overrides server default
  "model": "gpt-4o-mini",          // optional
  "api_key": "sk-...",             // optional
  "base_url": "https://..."        // optional, only for custom providers
}
```

The response is `application/x-ndjson` — one JSON object per line, with `event` types including:
`flow_node`, `flow_status`, `flow_detail`, `snapshot`, `sub_agents`, `llm_start`, `llm_chunk`, `plan`, `script`, `run`, `output`, `answer_chunk`, `answer`, `done`, `error`.

---

## Troubleshooting

**`playwright._impl._errors.Error: Executable doesn't exist`**
You forgot to run `playwright install chromium` after `pip install -r requirements.txt`.

**`uvicorn: command not found`**
Activate the venv first: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows).

**The status pill says "No server LLM key"**
That's fine — either fill in `.env`, or pick a provider in the UI for that run.

**A run errored with `Model returned non-JSON output`**
The harness already retries once with a stricter system message. If you're using a small open-source model, try a stronger one (e.g. `gpt-4o-mini` or `claude-sonnet-4-6`) — the planner has to emit strict JSON.

**Browser rendering hangs**
Some sites never finish `networkidle`. Uncheck **Render with browser** to fetch via plain HTTP instead — the rest of the pipeline still works for static and PHP/server-rendered pages.

**Result is empty**
Check the **Inspector → Generated code** panel and **Raw trace**. Often the page actually loaded a different URL (redirect to login, geo-block, etc.). The `snapshot.final_url` in the trace tells you.

**Port 8000 already in use**
Pass a different port: `uvicorn app.main:app --reload --port 8765` and visit `http://127.0.0.1:8765`.

---

## Safety & limits

- The generated Python is run in a `subprocess.run` with a wall-clock timeout. It is **not** a real sandbox. Read the code in the Inspector before running it against anything you don't fully trust.
- The crawler respects `Max pages` and the `CRAWL_MAX_CONCURRENCY` setting. Be polite — don't hammer sites you don't own.
- The agent will **not** bypass logins, CAPTCHAs, or paywalls. If you have permission, you can extend the crawler to take session cookies you supply yourself.
- The agent will **not** download private server-side source (PHP, JSP, ASP). It uses only what the browser sees — including PHP form actions, hidden fields, and visible API calls.

---

## License

MIT (unless your fork says otherwise). See `LICENSE`.
