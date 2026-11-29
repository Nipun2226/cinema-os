# Architecture Proposal

This document describes a proposed architecture. It is not a description of fully implemented modules.

## High-level flow

```text
Creative brief / script / references
                |
                v
       Director interface
                |
                v
       Project representation
                |
       +--------+---------+
       |                  |
       v                  v
  Vision pipeline   Cinematic reasoning
       |                  |
       +--------+---------+
                |
                v
       Task / agent orchestration
                |
                v
    Human review and approval gates
                |
                v
      Workflow adapters / exports
```

## Proposed boundaries

- **Director:** project input, creative constraints, approvals, and review.
- **Vision:** media ingestion and structured visual observations.
- **Intelligence:** reasoning over shot and sequence context.
- **Agents:** narrow task-specific workers with explicit inputs and outputs.
- **Workflow:** orchestration, provenance, state, and tool adapters.
- **Runtime:** model loading, device selection, and service lifecycle.

## Design constraints

1. Keep model-provider integrations behind adapters.
2. Store structured project metadata separately from source media.
3. Track provenance for source assets and model-generated outputs.
4. Make autonomous actions permissioned and auditable.
5. Keep GPU-intensive processing out of latency-sensitive UI paths.
6. Define interfaces and tests before implementing complex agents.

## Initial vertical slice

A sensible first prototype is a local media-inspection workflow:

1. Accept a user-selected image or short video.
2. Extract basic media metadata and representative frames.
3. Produce structured observations (not authoritative creative judgments).
4. Present observations with uncertainty and source timestamps.
5. Allow a filmmaker to correct or annotate the results.

This creates a measurable foundation before attempting end-to-end autonomous filmmaking.
