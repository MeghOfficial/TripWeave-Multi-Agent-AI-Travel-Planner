# TripWeave AI — Modular Multi-Agent AI Travel Planner

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://tripweave-2oij.onrender.com)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![PostgreSQL](https://img.shields.io/badge/Neon-PostgreSQL-336791?style=for-the-badge&logo=postgresql&logoColor=white)](https://neon.tech/)
[![Docker](https://img.shields.io/badge/Docker-Deployed-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

**TripWeave AI** is a production-deployed, multi-agent travel planning platform built with **LangGraph**, **FastAPI**, **Model Context Protocol (MCP)**, and **Neon Serverless PostgreSQL**. Rather than relying on a single monolithic LLM prompt, TripWeave orchestrates specialized research, planning, deterministic verification, and synthesis agents across parallel execution waves—streaming grounded travel itineraries in real time over Server-Sent Events (SSE).

**Live Application:** [https://tripweave-2oij.onrender.com](https://tripweave-2oij.onrender.com)  
**Health Check:** [https://tripweave-2oij.onrender.com/health](https://tripweave-2oij.onrender.com/health)

> **Cold-Start Note:** Hosted on Render's Free Tier (Singapore region) with Neon Serverless PostgreSQL. If the service has been idle for 15+ minutes, the initial request may take ~40–60 seconds while the Docker container and database compute wake up.

---

## Key Capabilities

* **Parallel Two-Wave Multi-Agent Orchestration:** Dynamically routes user requests through concurrent research agents (**Flights, Hotels, Weather**) synchronized via a deferred barrier before running concurrent planning agents (**Budget, Itinerary**).
* **Deterministic Feasibility Critic Loop (Zero LLM Calls):** Mathematically validates generated plans against user budget caps and multi-day weather forecasts, automatically routing budget overruns back to `hotel_agent` or rain/schedule conflicts back to `itinerary_agent` with a bounded retry cap to prevent infinite loops.
* **3-Layer Defense-in-Depth Guardrails:** Enforces pre-execution input filtering, per-agent MCP tool allowlists (least-privilege execution), and post-synthesis output grounding verification.
* **Tri-Memory & Persistent Thread Architecture:** Combines **Semantic** (long-term user preferences), **Episodic** (past trip context), and **Procedural** (planning behavior) memory with automatic Short-Term Memory (STM) summarization—persisted across sessions in **Neon PostgreSQL**.
* **Multi-Server MCP Integration:** Connects to local (`travel_utils` Open-Meteo server) and remote MCP tool servers alongside fallback API tools for flights, stays, live weather, and web research.
* **Real-Time SSE Streaming & Actionable Exports:** Streams live agent progress events and final itinerary tokens to the UI, with one-click **`.ics` Calendar** and **Google Maps Route** exports.
* **Cloud-Native Resilience:** Built-in exponential backoff retries (`retry_utils.py`) and zero-minimum PostgreSQL connection pooling (`min_size=0`) handle serverless database wake-ups, transient MCP timeouts, and LLM rate limits gracefully.

---

## System Architecture & LangGraph Workflow

TripWeave compiles its agentic pipeline into a stateful **LangGraph** DAG with conditional branching, fan-out/fan-in synchronization, and bounded self-correction loops:

```mermaid
flowchart TD
    START([START]) --> IG[input_guardrail]

    IG -->|blocked == True| BR[blocked_response]
    BR --> END([END])

    IG -->|blocked == False| MEM[memory_node<br/>Tri-Memory: Semantic, Episodic, Procedural]
    MEM --> SUP[supervisor<br/>Dynamic Wave 1 & Wave 2 Routing]

    SUP -->|Wave 1 active| F1[flight_agent]
    SUP -->|Wave 1 active| H1[hotel_agent]
    SUP -->|Wave 1 active| W1[weather_agent]
    SUP -->|No Wave 1 needed| PR[planning_router<br/>defer=True Barrier]

    F1 --> PR
    H1 --> PR
    W1 --> PR

    PR -->|Wave 2 active| B2[budget_agent]
    PR -->|Wave 2 active| I2[itinerary_agent]
    PR -->|No Wave 2 needed| FIN[final_agent]

    B2 --> CRIT[feasibility_critic<br/>0 LLM Calls: Budget & Weather Validation]
    I2 --> CRIT

    CRIT -->|Budget overrun| H1
    CRIT -->|Weather or schedule conflict| I2
    CRIT -->|Passed or retry cap reached| FIN

    FIN --> OG[output_guardrail<br/>Grounding & Cleanup Check]

    OG -->|Failed, max 1 retry| FIN
    OG -->|Passed & long thread| SUM[summarize_stm]
    OG -->|Passed & short thread| END

    SUM --> END

```

### Execution Lifecycle

1. **Input Guardrail (`input_guardrail`):** Screens incoming queries for prompt injection, unsafe content, or off-topic requests. Blocked requests exit immediately via `blocked_response` without consuming memory queries, MCP calls, or downstream LLM tokens.
2. **Tri-Memory Retrieval (`memory_node`):** Hydrates shared graph state with the user's cross-thread preferences, past trip facts, and conversation summary from Neon PostgreSQL.
3. **Dynamic Supervisor (`supervisor`):** Parses trip constraints (origin, destination, dates, budget, traveler count) and selects only the Wave 1 and Wave 2 agents required for the turn.
4. **Wave 1 — Parallel Research (`flight_agent`, `hotel_agent`, `weather_agent`):** Runs concurrently using isolated MCP tool allowlists, then synchronizes at `planning_router` (`defer=True`).
5. **Wave 2 — Parallel Planning (`budget_agent`, `itinerary_agent`):** Synthesizes cost breakdowns and day-by-day plans using Wave 1 findings and weather forecasts.
6. **Feasibility Critic (`feasibility_critic`):** Executes pure Python validation (`critic.py`) with **0 LLM calls**:
* **Budget overrun:** Routes back to `hotel_agent` to find lower-cost accommodations and re-runs `budget_agent` to recalculate totals.
* **Weather/itinerary conflict:** Routes back to `itinerary_agent` to swap outdoor plans for indoor alternatives on high-rain days.
* **Bounded Retry Cap:** Limits critic loops (`critic_retries` reset per turn) to guarantee predictable latency and prevent runaway API usage on impossible constraints.


7. **Final Synthesis & Output Guardrail (`final_agent` → `output_guardrail`):** Streams the polished, grounded itinerary live over SSE, validates output grounding (with up to 1 retry), and triggers `summarize_stm` when thread length crosses the summarization threshold.

---

## Core Engineering Highlights

### 1. Three-Layer Guardrail System (`guardrails.py`)

| Layer | Scope | Mechanism |
| --- | --- | --- |
| **Layer 1: Input Guardrail** | Pre-graph entry | Filters off-topic, abusive, or injection prompts with instant early exit. |
| **Layer 2: Action Guardrail** | Per-agent tool binding | Strict tool allowlists (e.g., `weather_agent` can only invoke `travel_utils_get_weather_forecast`), preventing unauthorized cross-domain tool execution. |
| **Layer 3: Output Guardrail** | Post-synthesis validation | Verifies final itinerary grounding and formatting consistency before finalizing the turn. |

### 2. Dual-Model LLM Strategy (`agents/llm_config.py`)

* **Fast Model (`GEMINI_FAST_MODEL`):** Handles low-latency routing, query extraction, tool calling, and structured helper steps.
* **Main Model (`GEMINI_MAIN_MODEL`):** Powers high-reasoning itinerary synthesis and nuanced travel planning.

### 3. Serverless PostgreSQL Memory & Pooling (`memory.py`)

* Uses `langgraph-checkpoint-postgres` for full multi-thread conversation checkpointing and state recovery.
* Configured with `psycopg_pool.ConnectionPool(min_size=0, max_size=5, max_idle=120, connect_timeout=10)` and `atexit.register(pool.close)` so Neon's free-tier compute can auto-suspend when idle while gracefully recovering on cold starts.

### 4. Fault Tolerance & Retry Backoff (`retry_utils.py`)

* Wraps **Neon PostgreSQL** calls (`backend.py`), **MCP tool invocations** (`mcp_client.py`), and **Gemini API** calls (`agents/`) with automated retries and backoff to survive cold starts, network resets, `429` rate limits, and `503` transient errors.

### 5. Trip Exports (`exports.py`)

* **Calendar Export (`.ics`):** Converts generated day-by-day travel schedules into standard iCalendar files importable into Google Calendar, Apple Calendar, and Outlook.
* **Google Maps Routes:** Builds structured multi-stop map links directly from itinerary locations.

---

## Tech Stack

| Category | Technologies |
| --- | --- |
| **Backend & Streaming** | Python 3.13, FastAPI, Uvicorn, Jinja2, Server-Sent Events (SSE) |
| **Agentic Orchestration** | LangGraph, LangChain Core, `langchain-google-genai`, LangSmith |
| **LLM Providers** | Google Gemini (`GEMINI_FAST_MODEL`, `GEMINI_MAIN_MODEL`) |
| **Tooling & Protocols** | Model Context Protocol (`mcp`, `langchain-mcp-adapters`), Local `travel_utils` MCP Server (Open-Meteo), Tavily Search, AviationStack |
| **Database & Persistence** | Neon Serverless PostgreSQL, `psycopg[binary,pool]`, `langgraph-checkpoint-postgres` |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript (SSE stream parser, thread sidebar, export actions) |
| **Deployment & DevOps** | Docker (`python:3.13-slim`), Render Web Services (Auto-Deploy on GitHub push) |

---

## Project Structure

```text
TripWeave-Multi-Agent-AI-Travel-Planner/
├── agents/                    # Modular LangGraph agent nodes & shared state
│   ├── llm_config.py          # Fast & main Gemini model configuration
│   ├── state.py               # TravelState schema & reducers
│   ├── utils.py               # Shared formatting & MCP agent runner helpers
│   ├── memory_agent.py        # Tri-memory retrieval & persistence node
│   ├── supervisor_agent.py    # Dynamic Wave 1 / Wave 2 routing supervisor
│   ├── flight_agent.py        # Wave 1 flight research agent
│   ├── hotel_agent.py         # Wave 1 accommodation research agent
│   ├── weather_agent.py       # Wave 1 Open-Meteo weather forecast agent
│   ├── budget_agent.py        # Wave 2 cost estimation & breakdown agent
│   ├── itinerary_agent.py     # Wave 2 day-by-day itinerary builder
│   ├── critic_agent.py        # Feasibility critic node & retry routing
│   └── final_agent.py         # Grounded response synthesizer
├── mcp_servers/               # Local MCP server implementations (travel_utils)
├── tools/                     # Direct tool integrations & fallbacks
│   ├── flight_tool.py         # Flight search helper & AviationStack logic
│   └── tavily_tool.py         # Tavily web search tool integration
├── templates/
│   └── index.html             # Chat UI, sidebar, and starter travel prompts
├── static/
│   ├── script.js              # SSE streaming client, thread management, exports
│   └── style.css              # Responsive layout & markdown styling
├── app.py                     # FastAPI server, health check, SSE & export routes
├── backend.py                 # LangGraph graph definition, compilation & runner
├── critic.py                  # Deterministic 0-LLM-call budget & weather evaluator
├── exports.py                 # .ics calendar & Google Maps route builders
├── guardrails.py              # Input, action allowlist, and output guardrails
├── mcp_client.py              # Multi-server MCP client with retries & fallbacks
├── memory.py                  # Neon Postgres ConnectionPool, checkpointer & store
├── retry_utils.py             # Exponential backoff retry helper
├── Dockerfile                 # Production container image (python:3.13-slim)
├── .dockerignore              # Container build exclusions
├── requirements.txt           # Pinned Python dependencies
└── README.md

```

---

## Environment Variables

Create a `.env` file in the project root for local development, or configure these keys in your cloud provider's environment settings (**do not** hardcode `PORT` on Render):

| Variable | Required | Description |
| --- | --- | --- |
| `DATABASE_URL` | Yes | Neon PostgreSQL connection string (`postgresql://...?sslmode=require`) |
| `GEMINI_API_KEY` | Yes | Google Gemini API key |
| `GEMINI_FAST_MODEL` | Yes | Fast Gemini model ID for routing, extraction, and tool calling |
| `GEMINI_MAIN_MODEL` | Yes | Main Gemini model ID for complex planning and final synthesis |
| `TAVILY_API_KEY` | Yes | Tavily API key for real-time web travel research |
| `AVIATIONSTACK_API_KEY` | Optional | AviationStack key for live flight data lookups |
| `DEFAULT_ORIGIN_IATA` | Optional | Default departure airport IATA code (e.g., `DEL`) |
| `LANGGRAPH_STRICT_MSGPACK` | Optional | Set `true` for strict checkpoint serialization |
| `LANGSMITH_TRACING` | Optional | Set `true` to enable LangSmith run tracing |
| `LANGSMITH_ENDPOINT` | Optional | LangSmith API endpoint (`https://api.smith.langchain.com`) |
| `LANGSMITH_API_KEY` | Optional | LangSmith API key for observability traces |
| `LANGSMITH_PROJECT` | Optional | LangSmith project name (e.g., `Travel Planner`) |

---

## Getting Started (Local Development)

### 1. Clone the Repository

```bash
git clone [https://github.com/MeghOfficial/TripWeave-Multi-Agent-AI-Travel-Planner.git](https://github.com/MeghOfficial/TripWeave-Multi-Agent-AI-Travel-Planner.git)
cd TripWeave-Multi-Agent-AI-Travel-Planner

```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

```

### 3. Configure `.env`

Create a `.env` file in the project root using the variables listed in the [Environment Variables](https://www.google.com/search?q=%23environment-variables) table above.

### 4. Run the Application

```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload

```

Open [http://127.0.0.1:8000](https://www.google.com/search?q=http://127.0.0.1:8000) in your browser and verify [http://127.0.0.1:8000/health](https://www.google.com/search?q=http://127.0.0.1:8000/health) returns:

```json
{"status": "ok", "message": "TripMate AI API is running"}

```

---

## Docker & Render Production Deployment

### Run Locally with Docker

```bash
docker build -t tripweave-ai .
docker run --rm -p 10000:10000 --env-file .env tripweave-ai

```

### Production Setup on Render

TripWeave is deployed as a **Docker Web Service** on Render:

* **Base Image:** `python:3.13-slim` with `ca-certificates` for HTTPS/TLS MCP and API connections
* **Entrypoint:** `exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers`
* **Health Check Path:** `/health`
* **Region:** Singapore (Southeast Asia)
* **Auto-Deploy:** Triggered automatically on pushes to `main`

---

## Observability

When `LANGSMITH_TRACING=true` is configured, every graph turn—including guardrail decisions, parallel Wave 1/Wave 2 latencies, MCP tool invocations, feasibility critic retries, and token streaming—is logged to **LangSmith** for end-to-end debugging and latency profiling.

---

## Author

**Megh Bavarva**

GitHub: [@MeghOfficial](https://github.com/MeghOfficial)
