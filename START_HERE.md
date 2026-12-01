# Start here — LHDN build pack V5

This package replaces V1–V4. It contains project instructions, one Agent Skill and topic-specific references, not an implemented application.

1. Extract the ZIP into the empty project directory. Preserve the hidden `.agents` folder. Do not include old monolithic guides in the workspace.
2. Open that directory in your coding agent. If the client supports skills in `.agents/skills`, the skill may be discovered automatically. Other clients may require configuration or a different skill location. The explicit file-reading fallback below works with agents that can read workspace files, even without native skills support. Do not install third-party skills unnecessarily.
3. Start LM Studio on loopback and load your existing Qwen3-Embedding-4B Q4_K_M model. Prepare Groq/Tavily keys; enter them in local `.env` when created, never paste them in chat or commit them.
4. Send the following execution prompt. The coding agent must implement and test the app, not ask for approval between phases. Review its actual results.

## Copy/paste execution prompt

Read `AGENTS.md` and activate the `lhdn-build` skill. If native skills are unavailable, explicitly read `.agents/skills/lhdn-build/SKILL.md` and follow its workflow. Implement the complete real LHDN Tax Intelligence Agent in this workspace now. Use progressive disclosure: read only the reference files needed for the current phase. Browse official documentation and verify installed APIs before each integration. Reuse my existing corpus and LM Studio Qwen3-Embedding-4B; use uv, LangChain, LangGraph, ChromaDB, Groq, Tavily and Streamlit as specified. No mock production backend and no phase-by-phase approval gates. Run tests, fix bugs, update build status, and deliver launch instructions, implementation references and a backend walkthrough. If an external service is unavailable, complete other work and report the exact blocker honestly. Do not just return a plan. These V5 instructions supersede all older guides.

## Format reference

https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills
https://agentskills.io/specification

The pack uses one task-oriented skill with on-demand references to avoid unnecessary overhead. This is not a guarantee that any particular coding client automatically discovers skills or forgets previously loaded context.
