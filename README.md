# DealRoom

AI due diligence on Cerebras with `gemma-4-31b`.

DealRoom analyzes either:

- a private PDF data room, or
- uploaded image exhibits, or
- a live public-company SEC filing

It uses a real Google ADK multi-agent pipeline:

- 4 specialist agents run in parallel
- 1 orchestrator ranks risks and produces the final memo
- 1 follow-up agent answers investor Q&A against the completed memo

## Current Status

The core implementation is in good shape and working:

- ADK multi-agent architecture is implemented
- specialist evidence routing is implemented
- page/section provenance and evidence IDs are implemented
- Docker setup is implemented and starts cleanly
- public-company EDGAR flow is implemented
- multimodal image exhibit ingestion is implemented
- optional Finnhub enrichment is implemented

It is not honest to call the full hackathon vision 100% complete yet.

Not implemented today:

- video input is not implemented
- native tool-calling is not used
- Cerebras structured outputs with strict schema mode are not used directly
- `reasoning_effort` is not exposed as a runtime option
- there is no automated benchmark harness proving Cerebras speed versus a second provider

So the current repo is strong for enterprise due diligence and multi-agent orchestration, but still incomplete against the full Track 1 multimodal ambition.

## What The App Does

For each run, DealRoom:

1. ingests a PDF, image exhibit set, or SEC filing
2. splits the source into structured evidence segments
3. attaches provenance to each segment
4. routes different evidence bundles to different specialists
5. runs the specialists in parallel with Google ADK
6. preserves evidence IDs into the orchestrator memo
7. renders citation chips and an evidence-trace panel in the UI

## Architecture

### Agent topology

| Agent | Responsibility |
|---|---|
| Financial analyst | Revenue, burn, margins, audit signals |
| Legal risk | IP, litigation, change-of-control, contract risk |
| Customer concentration | Concentration, churn, retention, bookings quality |
| Cap table | Preferences, SAFEs, anti-dilution, vesting |
| Orchestrator | Final verdict, ranked risks, follow-up questions |
| Memo follow-up | Post-analysis Q&A over the finished memo |

### Backend flow

| Layer | File |
|---|---|
| FastAPI entrypoints | `dealroom_app/api.py` |
| Source preparation | `dealroom_app/source_ingestion.py` |
| Evidence routing | `dealroom_app/evidence_routing.py` |
| ADK pipeline | `dealroom_app/pipeline.py` |
| Analysis streaming | `dealroom_app/analysis_service.py` |
| Prompt contracts | `dealroom_app/prompts.py` |
| Data models | `dealroom_app/schemas.py` |
| Cerebras LLM wrapper | `cerebras_llm.py` |

### Multi-agent design

This is not just 4 prompt variants reading the same blob.

The current design does the following:

- source text is converted into `SourceSegment` objects
- each segment carries provenance such as page number or filing section
- the evidence router scores segments per specialty
- each specialist receives a different routed evidence bundle
- each routed segment gets a stable evidence ID like `FIN-1` or `LEG-2`
- specialist findings must return citations
- the orchestrator preserves citations on ranked risks
- the frontend resolves those citations back to provenance

That is a substantive multi-agent split, not only prompt-level role-play.

## Input Modes

### 1. Private PDF data room

Upload a PDF containing financials, contracts, customer schedules, or cap table material.

Current implementation:

- extracts text with PyMuPDF
- creates one or more structured source segments
- records PDF page provenance
- runs the routed ADK pipeline

### 2. Public-company filing

Enter a ticker like `AAPL` and choose one of:

- `10-K`
- `10-Q`
- `8-K`

Current implementation:

- fetches the latest filing from SEC EDGAR
- extracts focused excerpts from the filing
- records section and character-range provenance
- optionally enriches the run with Finnhub price/news context

### 3. Multimodal image exhibits

Upload PNG or JPEG exhibits such as:

- scanned contracts
- cap table screenshots
- photographed pages
- board deck slides

Current implementation:

- sends each image to `gemma-4-31b` through Cerebras image input
- extracts structured diligence evidence from each exhibit
- preserves image provenance with `IMG-*` exhibit identifiers
- routes the extracted evidence into the same specialist pipeline

## UI Features

The frontend currently shows:

- live status updates over SSE
- per-agent completion timing
- final investment verdict and risk score
- ranked risks with citations
- evidence trace panel showing routed bundles
- live market context panel for public-company runs
- memo follow-up Q&A

## Setup

### Local

```bash
cd dealroom
pip install -r requirements.txt
printf "CEREBRAS_API_KEY=your_key_here\n" > .env
python main.py
```

Open `http://localhost:8000`.

Optional environment variables:

```bash
FINNHUB_API_KEY=your_finnhub_key
SEC_USER_AGENT="DealRoom demo your-email@example.com"
```

Notes:

- `CEREBRAS_API_KEY` is required
- `FINNHUB_API_KEY` enables live quote/news enrichment
- `SEC_USER_AGENT` should be set for SEC requests

### Docker

```bash
cd dealroom
docker compose up --build -d
docker compose logs --tail=80
```

The container exposes the app at `http://localhost:8001`.

Verified in this repo:

- image builds successfully
- container starts successfully
- `GET /health` returns `{"status":"ok","model":"gemma-4-31b","framework":"google-adk","finnhub_configured":false}` when Finnhub is unset

## API Surface

| Route | Method | Purpose |
|---|---|---|
| `/` | `GET` | Serve the frontend |
| `/health` | `GET` | Health/status check |
| `/analyze` | `POST` | Analyze uploaded PDF |
| `/analyze/images` | `POST` | Analyze uploaded image exhibits |
| `/analyze/company` | `POST` | Analyze latest SEC filing for a ticker |
| `/followup` | `POST` | Ask Q&A against the final memo |

## Important Implementation Truths

These are the claims this repo can support today.

| Claim | Status | Notes |
|---|---|---|
| Uses Google ADK multi-agent orchestration | Yes | `ParallelAgent` + `SequentialAgent` |
| Uses Cerebras `gemma-4-31b` | Yes | standard Cerebras API base URL |
| Uses routed evidence per specialist | Yes | implemented |
| Preserves citations and provenance into UI | Yes | implemented |
| Supports multimodal image input | Yes | uploaded exhibits are vision-indexed by Gemma 4 |
| Supports video input | No | not implemented |
| Uses native tool-calling | No | text-in/text-out wrapper today |
| Uses strict structured outputs from Cerebras API | No | prompt-constrained JSON, then parsed |
| Exposes `reasoning_effort` | No | not configurable yet |
| Demonstrates side-by-side provider benchmark | No | not implemented yet |

## External Benchmark Snapshot

DealRoom does not yet have a native in-app benchmark mode.

However, a live external benchmark was run against a DealRoom-style financial diligence prompt using the existing multi-provider harness from the sibling `mirrormind` project.

Method:

- 4 runs per provider
- first run discarded as warmup
- median taken across the remaining 3 runs
- text-only streamed completion
- same diligence-style prompt structure for both providers

Snapshot result:

| Provider | Median TTFT | Median Total Latency |
|---|---:|---:|
| Cerebras `gemma-4-31b` | `180ms` | `283ms` |
| SambaNova `gemma-4-31B-it` | `6319ms` | `7258ms` |

Observed takeaway:

- Cerebras was about `35x` faster on TTFT
- Cerebras was about `25.6x` faster on total latency

Important caveat:

- this was a valid live provider comparison
- it was not run through a native DealRoom benchmark endpoint or UI
- the comparison harness reports TTFT and total latency reliably
- its output-speed figure is less trustworthy because it is based on streamed content chunk counting, not a true provider token-per-second metric

## Demo Guidance

### Strongest current demo

The most credible demo today is:

1. run a public-company filing like `AAPL 10-K` or `NVDA 10-K`
2. show the 4 parallel specialist agents
3. show the evidence-trace panel
4. click through ranked risks with citations
5. ask follow-up questions against the memo

This tells a good Track 3 story:

- real enterprise workflow
- real source documents
- clear multi-agent coordination
- inspectable evidence trail

### Best private-data-room demo

Use a synthetic 8 to 12 page PDF containing:

- financial statements with burn/runway issues
- a customer concentration table
- an IP assignment problem
- a cap table red flag

The best demo moment is a hidden red flag that only one specialist is likely to surface, then showing the exact evidence citation in the UI.

## Hackathon Track Fit

### Where the repo is strong now

- Track 1: real agent collaboration
- Track 3: enterprise relevance and implementation quality
- Cerebras speed story: parallel specialist execution and interactive memo generation

### Where the repo still needs work for maximum odds

- add benchmark mode comparing Cerebras versus another provider
- expose Cerebras timing/usage more explicitly in the UI
- optionally add tool-calling or strict structured outputs to tighten agent contracts

## Cerebras And Gemma 4 FAQ

### Which model is available for the hackathon?

For this hackathon, the hosted variant is:

- Model ID: `gemma-4-31b`

This is the only Gemma 4 variant available to participants during the event.

### Is a separate preview endpoint required?

No. Gemma 4 uses the standard Cerebras Inference API with a standard Cerebras API key.

### Is Gemma 4 available during the event?

Yes, but it remains in private preview during the hackathon. Participants need access approval via the capacity increase request form:

- <https://forms.gle/vkoZBxQBytxJWBDW7>

### Does Cerebras support image input for Gemma 4?

Yes. Cerebras supports Gemma 4 image input through the OpenAI-compatible Chat Completions API.

Important format note:

- image input uses `image_url`
- only Base64 data URIs are supported currently
- hosted image URLs are not supported currently

DealRoom now implements this for uploaded image exhibits.

### Does Cerebras support structured outputs and tool-calling?

Yes. Cerebras supports both, including strict mode.

DealRoom does not yet use those capabilities directly in the current wrapper.

### Is reasoning mode available?

Yes. Reasoning is off by default on Cerebras unless `reasoning_effort` is set.

DealRoom does not yet expose `reasoning_effort` as a user-facing setting.

### Can we compare against another provider?

Yes. A second provider such as Gemini can be used for baseline speed comparison, but Cerebras + Gemma 4 should remain the primary path.

For this repo specifically, an external live comparison was run against SambaNova and showed:

- Cerebras median TTFT: `180ms`
- SambaNova median TTFT: `6319ms`
- Cerebras median total latency: `283ms`
- SambaNova median total latency: `7258ms`

This benchmark is documented here, but is not yet wired into the DealRoom app itself.

## Cerebras Documentation

- Gemma 4 31B: <https://inference-docs.cerebras.ai/models/gemma-4-31b>
- Image Inputs: <https://inference-docs.cerebras.ai/capabilities/image-inputs>
- Chat Completions API Reference: <https://inference-docs.cerebras.ai/api-reference/chat-completions>
- Reasoning on Cerebras: <https://inference-docs.cerebras.ai/capabilities/reasoning#gemma-4-31b-reasoning_effort>

## Bottom Line

DealRoom is now a solid ADK-based, evidence-routed due diligence system on Cerebras.

What is complete:

- core backend architecture
- Gemma image-input exhibit ingestion
- routed multi-agent analysis
- provenance and citation traceability
- Dockerized deployment
- interactive frontend

What is not complete:

- multimodal Gemma video workflow
- native Cerebras tool-calling / strict structured outputs
- benchmark-grade speed comparison mode

That is the correct repo truth today.
