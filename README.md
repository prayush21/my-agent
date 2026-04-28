# Product Image Generation Agent Pipeline

An AI-powered multi-agent system built with **Google ADK** and **Gemini** models that generates photorealistic product-in-environment images, runs automated quality checks, and provides aesthetic design review.

## Architecture

This system combines three agentic design patterns from Google's architecture documentation:

```
SequentialAgent (Root Pipeline)
│
├── 1. ImageGeneratorAgent (LlmAgent)
│       Generates the initial product-in-environment image
│
├── 2. QualityControlLoop (LoopAgent, max 3 iterations)
│   │
│   ├── ParallelQualityCheckers (ParallelAgent)
│   │   ├── LightingCheckerAgent      → lighting_feedback
│   │   ├── TextureCheckerAgent       → texture_feedback
│   │   ├── MeasurementsCheckerAgent  → measurements_feedback
│   │   └── CornerCheckerAgent        → corner_feedback
│   │
│   ├── FeedbackAggregatorAgent
│   │       Consolidates PASS/FAIL from all checkers
│   │
│   └── RegeneratorOrExitAgent
│           If PASS → exits loop
│           If FAIL → regenerates image with corrections
│
└── 3. DesignDirectorAgent (LlmAgent)
        Final aesthetic review, rating (X/10), and critical feedback
```

```mermaid
flowchart TD
    User(["👤 User Input\n(product + environment description)"])

    subgraph ROOT["SequentialAgent — ProductImagePipeline"]
        direction TB

        subgraph STEP1["Step 1"]
            IMG["🖼️ ImageGeneratorAgent\n(LlmAgent)\ngemini-2.5-flash"]
        end

        subgraph STEP2["Step 2 — QualityControlLoop (LoopAgent, max 3 iterations)"]
            direction TB

            subgraph PARALLEL["ParallelQualityCheckers (ParallelAgent)"]
                direction LR
                LC["💡 LightingCheckerAgent"]
                TC["🪵 TextureCheckerAgent"]
                MC["📐 MeasurementsCheckerAgent"]
                CC["🔲 CornerCheckerAgent"]
            end

            AGG["📋 FeedbackAggregatorAgent\n(LlmAgent)\nConsolidates PASS / FAIL"]

            REG{"🔁 RegeneratorOrExitAgent\n(LlmAgent)"}

            PASS["✅ exit_loop\n(all checks passed)"]
            REGEN["🔄 Regenerate Image\nwith corrections"]
        end

        subgraph STEP3["Step 3"]
            DD["🎨 DesignDirectorAgent\n(LlmAgent)\nAesthetic review + rating"]
        end
    end

    Output(["📊 Final Output\ngenerated image + design_director_review"])

    User --> STEP1
    STEP1 --> STEP2
    IMG -->|"generated_image_description\n→ state"| PARALLEL

    LC -->|"lighting_feedback"| AGG
    TC -->|"texture_feedback"| AGG
    MC -->|"measurements_feedback"| AGG
    CC -->|"corner_feedback"| AGG

    AGG -->|"aggregated_feedback"| REG

    REG -->|"OVERALL_VERDICT = PASS"| PASS
    REG -->|"OVERALL_VERDICT = FAIL"| REGEN
    REGEN -->|"updated image description\n(next iteration)"| PARALLEL
    PASS --> STEP3
    STEP3 --> Output

    style ROOT fill:#f0f4ff,stroke:#4a6cf7,stroke-width:2px
    style STEP1 fill:#e8f5e9,stroke:#43a047,stroke-width:1px
    style STEP2 fill:#fff8e1,stroke:#fb8c00,stroke-width:1px
    style STEP3 fill:#fce4ec,stroke:#e91e63,stroke-width:1px
    style PARALLEL fill:#fffde7,stroke:#f9a825,stroke-width:1px,stroke-dasharray:4
    style PASS fill:#c8e6c9,stroke:#388e3c
    style REGEN fill:#ffe0b2,stroke:#e65100
```

### Patterns Used

| Pattern                    | ADK Agent         | Usage                                     |
| -------------------------- | ----------------- | ----------------------------------------- |
| **Sequential** (Pattern 2) | `SequentialAgent` | Orchestrates the overall pipeline         |
| **Parallel** (Pattern 3)   | `ParallelAgent`   | Runs 4 quality checkers concurrently      |
| **Loop** (Pattern 4)       | `LoopAgent`       | Iterative refinement until quality passes |

## Agents

### Image Generator Agent

- **Model:** `gemini-2.0-flash-exp` (native image generation)
- Takes product description, environment description, product image URI, and optional texture image URI
- Crafts detailed prompts and calls the image generation tool

### Quality Checker Agents (4 parallel)

- **Model:** `gemini-2.5-flash`
- Each evaluates one aspect against 6 criteria, outputting PASS/FAIL + specific corrections

| Checker          | Evaluates                                                                           |
| ---------------- | ----------------------------------------------------------------------------------- |
| **Lighting**     | Light source consistency, color temperature, shadows, highlights, ambient occlusion |
| **Texture**      | Material fidelity, surface detail, scale, light interaction, color accuracy         |
| **Measurements** | Scale, proportions, perspective, symmetry, dimensional consistency                  |
| **Corner**       | Edge sharpness, corner definition, boundaries, bevels, contact edges                |

### Feedback Aggregator

- **Model:** `gemini-2.5-flash`
- If ANY checker fails → overall FAIL with consolidated corrections
- If ALL pass → overall PASS

### Regenerator / Exit Agent

- **Model:** `gemini-2.0-flash-exp`
- On PASS: calls `exit_loop` tool to break out of the LoopAgent
- On FAIL: regenerates image incorporating all correction feedback

### Design Director Agent

- **Model:** `gemini-2.5-flash`
- Reviews: Environmental Fit, Visual Composition, Color Harmony, Mood & Atmosphere, Commercial Appeal
- Provides ratings (X/10) and critical feedback
- Final verdict: APPROVED / APPROVED WITH MINOR REVISIONS / NEEDS REWORK

## Setup

### Prerequisites

- Node.js 18+
- Google API key with Gemini access

### Install

```bash
npm install
```

### Configure

Set your Google API key:

```bash
export GOOGLE_API_KEY="your-api-key-here"
```

### Run

**Web UI (recommended for development):**

```bash
PORT=8010 npx --no-install adk web --host 127.0.0.1 --port 8010 agent.ts
```

or with explicit host/port matching the container:

```bash
npm run web:deploy-like
```

**Command line:**

```bash
npx --no-install adk run agent.ts
```

## Deploy on the Web

This project can be deployed directly as a containerized ADK web app.

### 1. Required environment variable

Set one of the following in your hosting provider:

- `GOOGLE_API_KEY`
- `GEMINI_API_KEY`

If neither is set, the app still runs, but image generation falls back to mock PNG output.

To use Vertex AI instead, set:

- `GOOGLE_GENAI_USE_VERTEX=true`
- `GOOGLE_CLOUD_PROJECT`
- `GOOGLE_CLOUD_LOCATION`

If a Vertex flag is set without `GOOGLE_CLOUD_PROJECT`, the app falls back to `GEMINI_API_KEY` / `GOOGLE_API_KEY` when one is available.

### 2. Deploy using Docker (Railway / Render / Fly / Cloud Run)

This repo now includes a `Dockerfile` and `.dockerignore`.

Build and run locally:

```bash
docker build -t product-image-agent .
docker run --rm -p 8080:8080 -e GOOGLE_API_KEY="$GOOGLE_API_KEY" product-image-agent
```

Then open:

- `http://localhost:8080/dev-ui/` (ADK UI)

### 3. Recommended start command (if your host uses command instead of Docker CMD)

```bash
npx --no-install adk web --host 0.0.0.0 --port $PORT agent.ts
```

### 4. Cloud Run deploy

The default deploy script loads `.env`, validates required settings, and uses this repository's Dockerfile and lockfile:

```bash
npm run deploy:cloudrun
```

Use `npm run deploy:cloudrun:private` for an authenticated Cloud Run service.

The deploy script defaults Cloud Run to `2Gi` memory, `2` CPU, `concurrency=1`, `timeout=900`, and `max-instances=1` so large image uploads and ADK's in-memory sessions behave like local development. Override with `CLOUD_RUN_MEMORY`, `CLOUD_RUN_CPU`, `CLOUD_RUN_CONCURRENCY`, `CLOUD_RUN_TIMEOUT`, or `CLOUD_RUN_MAX_INSTANCES`.

### 5. Health check

Once deployed, verify with:

```bash
curl -I https://<your-domain>/
```

## State Flow

Data passes between agents via session state keys:

```
User Input → product_description, environment_description, product_image_uri, texture_image_uri
                │
                ▼
ImageGeneratorAgent → generated_image_description
                │
                ▼
ParallelCheckers → lighting_feedback, texture_feedback, measurements_feedback, corner_feedback
                │
                ▼
FeedbackAggregator → aggregated_feedback
                │
                ▼
RegeneratorOrExit → (updates generated_image_description if regenerating, or exits loop)
                │
                ▼
DesignDirector → design_director_review
```

## Production Integration

The `generate_product_image` tool currently returns a mock response. To use real image generation, replace the mock in `agent.ts` with:

- **Google Imagen 3 API** — `imagen-3.0-generate-002`
- **Gemini 2.0 Flash** native image generation
- **Vertex AI Imagen** endpoint

See the `PRODUCTION INTEGRATION POINT` comment in the tool's `execute` function.

## Example Usage

Through the ADK web UI, send a message like:

> Generate an image of a mid-century modern walnut coffee table placed in a Scandinavian-style living room with white walls, light oak flooring, and natural daylight coming through large windows. The table has a warm honey finish with visible grain pattern.

The pipeline will:

1. Generate the initial image
2. Run all 4 quality checks in parallel
3. Regenerate if any check fails (up to 3 times)
4. Deliver a design director review with ratings and feedback
