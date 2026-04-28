# Interior Designer Agent Implementation Plan

This document describes a robust implementation approach for a system that, given a window image, recommends suitable blinds/shades, renders realistic options, compares them, and suggests the best fit.

## Objective

Given one window photo, the system should return:

1. Top 3 blind/shade options with realistic renders.
2. A comparison table with meaningful criteria.
3. A final recommendation with rationale and trade-offs.

## Core Strategy

Use two loops:

1. Fast recommendation loop to shortlist the best 3-5 products.
2. High-fidelity visualization loop (existing pipeline in `agent.ts`) to render and critique finalists before presenting ranked recommendations.

## System Architecture

### 1) Product Intelligence Layer

Build a structured catalog from the Window Products folder and related assets.

Catalog fields should include:

- Product family and type (roller, roman, cellular, aluminum, vinyl, bamboo, etc.)
- SKU or internal ID
- Color and finish (white, silver, beige, wood tones, etc.)
- Texture and material attributes from swatches and closeups
- Functional attributes (blackout/filtering, insulation, moisture suitability, cleaning effort, safety)
- Price band and lead-time
- Linked image assets (swatch, closeup, lifestyle/reference)

### 2) Scene Understanding Layer

Analyze uploaded window image and produce a structured scene profile.

Extract:

- Room type probability (bedroom, living room, office, kitchen, etc.)
- Style signals (modern, warm, minimalist, rustic, etc.)
- Dominant palette and contrast level
- Window geometry (single/double/triple panel, approximate aspect ratio)
- Lighting context (bright daylit vs low-light)
- Practical constraints (privacy risk, glare risk, moisture risk)

### 3) Candidate Generation Layer

Generate product candidates in two passes:

1. Hard-filter by constraints:

- Geometry compatibility
- Moisture and room suitability
- Privacy and light requirement compatibility

2. Style retrieval and diversification:

- Retrieve semantically similar products from structured + vector search
- Apply diversity control so shortlist does not collapse to one type/color

### 4) Visualization Layer

For each finalist candidate:

- Render product on the exact uploaded window image
- Generate 1-2 tasteful variants where needed
- Run quality control checks (alignment, realism, occlusion, color consistency)
- Retry/refine failed renders until quality threshold is met

### 5) Evaluation and Ranking Layer

Score each candidate on multiple dimensions:

- Style fit
- Functional fit
- Render confidence/realism
- Cost fit
- Maintenance practicality

Composite score formula:

$$
S = w_s S_{style} + w_f S_{function} + w_r S_{render} + w_c S_{cost} + w_m S_{maint}
$$

Suggested default weights:

- Style fit: 0.30
- Functional fit: 0.30
- Render quality/confidence: 0.20
- Cost fit: 0.10
- Maintenance: 0.10

Weight profiles can be tuned by client preference:

- Design-forward profile increases style weight
- Practical profile increases function/maintenance/cost weight

### 6) Explainability Layer

For each recommendation, provide:

- Why this option fits this specific room and window
- Where it may underperform
- Which alternative is better if priorities shift (more privacy, more daylight, warmer look, lower cost)
- Confidence and uncertainty notes

## Agent Topology

Use a multi-agent graph orchestrated by a design director.

Agents:

1. Intake Agent

- Validates input quality
- Collects user preferences (budget, style mood, privacy preference)

2. Vision Analyst Agent

- Produces scene profile from the uploaded image

3. Product Curator Agent

- Retrieves top-N candidates from catalog and embeddings

4. Fit Scoring Agent

- Applies deterministic constraints and model-based scoring

5. Visualization Agent

- Calls current image-generation/edit pipeline for final candidates

6. Quality Control Agent

- Rejects artifacts and requests rerenders

7. Design Director Agent

- Produces ranked comparison and final recommendation narrative

8. Optional Critic Agent

- Challenges top choice and validates robustness

## Data Contracts

### Product schema

- product_id
- family
- type
- material
- color
- pattern
- opacity/light control
- privacy level
- insulation score
- moisture suitability
- maintenance level
- cost_band
- image_refs
- tags

### Scene schema

- scene_id
- room_type_probs
- style_tags
- palette
- window_layout
- daylight_level
- constraint_flags
- confidence_map

### Recommendation schema

- candidate_id
- dimension scores
- overall score
- render_ids
- rationale
- caveats
- confidence

### Feedback schema

- chosen or rejected options
- rejection reason
- final selected SKU

## Comparison Framework

The comparison output should include:

1. Aesthetic harmony
2. Light behavior (diffuse vs blackout)
3. Privacy behavior (day/night)
4. Thermal/acoustic benefits
5. Maintenance effort
6. Budget fit
7. Installation complexity (if relevant)

Also label:

- Best overall
- Best value
- Best bold alternative

## Guardrails

1. Reject low-resolution or blurry input images.
2. Never claim unsupported product attributes; only catalog-backed facts.
3. Attach confidence scores and avoid overconfident language.
4. Enforce recommendation diversity.
5. Include human override/review path for professional designers.

## Evaluation Plan

### Offline benchmark

- Build a benchmark set of 100-300 window images across styles and room types.
- Collect expert designer labels for acceptable top options.

### Metrics

- Top-3 acceptance rate by designers
- Pairwise preference win rate vs baseline
- Render realism pass rate
- Explanation usefulness rating

### Pilot metrics

- Save/share/select behavior
- Explicit rejection reasons to improve scoring and retrieval

## Rollout Plan

### Phase 1: Catalog + constraints

- Build structured product catalog
- Return shortlist without rendering

### Phase 2: Rendered shortlist

- Integrate rendering for top 3
- Add quality gates and rerender policy

### Phase 3: Ranking + explanation

- Add composite scoring and comparison cards
- Add recommendation narratives

### Phase 4: Learning loop

- Use user feedback to tune retrieval, weights, and explanation quality

## Key Design Choice

Use hybrid intelligence:

1. Deterministic rules for hard constraints.
2. Learned retrieval/scoring for style and fit.
3. LLM orchestration for synthesis and explanations.

This balances reliability with high-quality design recommendations.
