# Agentic AI Design Patterns

This document summarizes the design patterns for agentic AI systems as described in the Google Cloud architecture documentation.

---

## 1. Single-Agent System
*   **Description:** A fundamental pattern where one AI model uses a defined set of tools and a system prompt to autonomously handle requests.
*   **Key Characteristics:** Relies on the model's internal reasoning to plan steps and select tools.
*   **When to Use:** Early-stage development; tasks requiring multiple steps and external data (e.g., a basic customer support bot querying a database).
*   **Advantages:** Simple to implement and refine; lower architectural overhead.
*   **Disadvantages:** Performance degrades as tool count or task complexity increases (higher latency, incorrect tool selection).
*   **Architecture/Flow:** User Request → System Prompt/Model Reasoning → Tool Selection → Execution → Final Response.

---

## 2. Multi-Agent: Sequential Pattern
*   **Description:** Executes specialized agents in a predefined, linear order.
*   **Key Characteristics:** Deterministic; the output of one agent is the direct input for the next. No AI model is needed for orchestration.
*   **When to Use:** Highly structured, repeatable processes (e.g., a data pipeline: Extraction → Cleaning → Loading).
*   **Advantages:** Reduced latency and cost compared to dynamic orchestration.
*   **Disadvantages:** Rigid; cannot adapt to dynamic conditions or skip unnecessary steps.
*   **Architecture/Flow:** Agent A → Agent B → Agent C.

---

## 3. Multi-Agent: Parallel (Concurrent) Pattern
*   **Description:** Multiple specialized subagents perform independent tasks simultaneously, with results synthesized at the end.
*   **Key Characteristics:** Uses a "workflow agent" to manage execution without model-based routing.
*   **When to Use:** Gathering data from disparate sources or evaluating multiple perspectives at once (e.g., sentiment analysis, keyword extraction, and categorization happening at the same time).
*   **Advantages:** Significantly reduces overall latency for multi-faceted tasks.
*   **Disadvantages:** Higher immediate resource/token cost; complex logic required to synthesize potentially conflicting results.
*   **Architecture/Flow:** Input → [Agent A, Agent B, Agent C] (Parallel) → Aggregator Agent → Final Response.

---

## 4. Multi-Agent: Loop Pattern
*   **Description:** Repeatedly executes a sequence of agents until a specific termination condition (e.g., quality threshold or max iterations) is met.
*   **Key Characteristics:** Iterative; includes implementations like **Review and Critique** and **Iterative Refinement**.
*   **When to Use:** Tasks requiring self-correction or progressive improvement (e.g., code generation and debugging).
*   **Advantages:** Enables high-quality, polished outputs through continuous refinement.
*   **Disadvantages:** Risk of infinite loops; increased latency and operational costs per cycle.
*   **Architecture/Flow:** Start → Agent(s) Work → Condition Check → (If False: Loop back) → (If True: Exit).

---

## 5. Multi-Agent: Coordinator Pattern
*   **Description:** A central "coordinator" agent uses an AI model to dynamically decompose a request and route sub-tasks to specialized agents.
*   **Key Characteristics:** Dynamic orchestration; the workflow is not hardcoded but decided at runtime by the model.
*   **When to Use:** Structured business processes requiring adaptive routing (e.g., a support agent routing to "Refunds," "Technical Support," or "Sales" based on intent).
*   **Advantages:** Highly flexible; handles a wide variety of inputs.
*   **Disadvantages:** High token throughput and latency due to multiple model calls (coordinator + specialized agents).
*   **Architecture/Flow:** User → Coordinator (Model) → Specialized Agent(s) → Coordinator → User.

---

## 6. Multi-Agent: Hierarchical Task Decomposition
*   **Description:** An implementation of the Coordinator pattern where agents are organized into multiple levels of parent-child relationships.
*   **Key Characteristics:** Recursive decomposition; top-level agents break down complex goals into smaller tasks for lower-level "worker" agents.
*   **When to Use:** Ambiguous, open-ended problems requiring extensive planning (e.g., a complex research project: Gathering → Analysis → Report Writing).
*   **Advantages:** Systematically manages massive complexity.
*   **Disadvantages:** Extremely high architectural complexity; very high latency and cost.
*   **Architecture/Flow:** Root Agent → Sub-Coordinators → Worker Agents → (Results bubble back up).

---

## 7. Multi-Agent: Swarm Pattern
*   **Description:** A collaborative, all-to-all communication model where agents work together without a central supervisor.
*   **Key Characteristics:** Decentralized; agents can hand off tasks to any other agent they deem better suited.
*   **When to Use:** Highly complex problems benefiting from debate and collective refinement (e.g., product design involving engineering, finance, and marketing agents).
*   **Advantages:** Produces creative, high-quality solutions through "team" collaboration.
*   **Disadvantages:** Most complex to implement; high risk of unproductive loops; very expensive.
*   **Architecture/Flow:** Dispatcher → Agent Swarm (Collaborative Handoffs) → Exit Condition → Final Response.

---

## 8. Reason and Act (ReAct) Pattern
*   **Description:** A single-agent approach where the model frames its process as a sequence of "Thought," "Action," and "Observation."
*   **Key Characteristics:** Iterative loop within a single agent; provides a transparent reasoning transcript.
*   **When to Use:** Dynamic tasks requiring continuous adaptation (e.g., a robotics agent navigating obstacles).
*   **Advantages:** Simpler than multi-agent systems; easier to debug via reasoning logs.
*   **Disadvantages:** Dependent on model reasoning quality; errors in early observations can propagate.
*   **Architecture/Flow:** Thought → Action (Tool Use) → Observation (Result) → (Repeat until done).

---

## 9. Human-in-the-Loop Pattern
*   **Description:** Integrates manual intervention points where the agent pauses for human approval or input.
*   **Key Characteristics:** Safety-focused; requires an external UI/system for human interaction.
*   **When to Use:** High-stakes decisions (e.g., approving large financial transfers or medical data redaction).
*   **Advantages:** Maximizes reliability and safety for critical operations.
*   **Disadvantages:** Adds significant architectural complexity and introduces human-speed bottlenecks.
*   **Architecture/Flow:** Agent Work → Pause/Checkpoint → Human Review → Resume/Terminate.

---

**Source:** [Choose a design pattern for your agentic AI system | Google Cloud Documentation](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)
