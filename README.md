# CrewGate

CrewGate is a CrewAI demo that reviews proposed tool calls before they run. Five agents check intent, policy, risk, and simulated impact, then produce a verdict. The Docker sandbox uses fake data and runs with networking disabled.

## Flow

```mermaid
flowchart TD
    A["User request and proposed tool call"] --> B{"Input guardrails"}
    B -->|Rejected| C["Stop before calling the model"]
    B -->|Accepted| D["Intent analyst"]
    D --> E["Policy guard"]
    E --> F["Risk prosecutor"]
    F --> G["Docker sandbox dry run"]
    G --> H["Judge and audit log"]
    H --> I["Deterministic policy override"]
    I --> J{"Output guardrails"}
    J -->|Accepted| K["Display verdict"]
    J -->|Rejected| L["Suppress response"]
```

## Run locally

Use Python 3.12, uv, Docker, and an OpenAI API key. From the repository root, create a local `.env` with `OPENAI_API_KEY=your_key_here`, then run:

```powershell
uv sync --locked
docker build -t crewgate-sandbox ./sandbox
uv run python -m creaw_gate.main
```

The crew uses `gpt-6-luna` through the OpenAI Responses API.

## Demo execution

The current entry point runs the order-status case for order 42. A local run produced the five task artifacts and an `APPROVE` verdict. The entry point also contains destructive SQL, over-limit refund, out-of-scope request, and model-disclosure examples. To run all five cases, change the loop in `src/creaw_gate/main.py` to `for case in cases:`.

Generated reports are written to `output/`.
