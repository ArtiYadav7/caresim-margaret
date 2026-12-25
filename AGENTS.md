# CareSim — Margaret

- Follow the current phase in [PLAN.md](PLAN.md). Update it as work is verified.
- Use React, TypeScript, Vite, Tailwind CSS and Lucide for the UI. Use FastAPI and Pydantic for the API. Keep provider adapters and simulation rules separate from HTTP handlers. Store sessions in memory.
- Use fictional data only. Keep credentials server-side and out of Git. Never persist recordings or transcripts. Keep identity, transcript and audio content out of telemetry.
- Margaret is a fictional 82-year-old with mild memory loss. Preserve her agency and dignity. Consent is voluntary and reversible. Respecting refusal is a successful outcome.
- A student distress intervention takes priority over roleplay. Direct the student to a trainer and require an explicit new session before roleplay can resume. Distinguish student distress from hypothetical language and Margaret's feelings.
- Use mock providers for automated tests. Verify exact model IDs, capabilities and free-tier limits before live provider work. Label simulated and live behaviour in the UI and demo. Do not deploy, push or use paid services without approval.
- On Windows PowerShell, use `npm.cmd` and invoke Python through the virtual environment directly. Keep dependencies lean.
