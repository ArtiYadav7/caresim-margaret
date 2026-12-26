# CareSim — Margaret

CareSim is an AI-powered communication training prototype for Gemini Education. The student practises asking Margaret, a fictional 82-year-old resident with mild memory loss, whether she would like a shower. The exercise covers listening and reassurance, voluntary and reversible consent, and dignity through attention to warmth, privacy and fear of slipping. Respecting Margaret’s refusal is a valid outcome. Use fictional practice content only.

## What the simulator does

- Supports microphone and typed replies, automatic voice submission, optional transcript review, playback and replay, mute, pause, restart and a session timer.
- Keeps bounded session memory. Margaret recalls practical commitments such as a warm bathroom, a non-slip mat and a closed door. Rushing or pressure can increase resistance. Respectful communication and apology can rebuild trust gradually.
- Keeps shower consent under server control. A towel offer is a separate choice. Pressure, refusal and withdrawal take precedence over progress toward agreement.
- Provides a manual trainer stop and server checks for personal distress. The dialogue model can request a check-in. Only the server confirms distress from the student's words. A stop suspends roleplay, shows and locally speaks the Facilitator notice, and requires an explicit new session. An unclear safety check uses a neutral notice and technical feedback.
- Generates formative feedback for communication, consent and dignity from completed turns, with exact excerpts and examples. The disclosure that triggered a safety stop is excluded from feedback. This is educational simulation guidance.

## Architecture and voice flow

React 19, TypeScript, Vite, Tailwind CSS and Lucide provide the UI. Python, FastAPI, Pydantic and HTTPX handle validation, in-memory sessions and provider calls.

```mermaid
flowchart LR
    UI["React practice UI"] -->|"PCM WAV or typed reply"| API["FastAPI request validation"]
    API --> SIM["Session service and safety checks"]
    SIM <-->|"Live transcription and dialogue"| GROQ["Groq Whisper and GPT-OSS"]
    SIM -->|"Margaret's lines only"| TTS["Groq Orpheus or Gemini Gacrux"]
    TTS -->|"WAV through FastAPI"| UI
    SIM -->|"Replies, feedback and safety notices"| UI
    UI -->|"Browser mode, fallback or Facilitator audio"| DEVICE["Local browser speech"]
```

1. The browser captures a short clip and converts it to 16 kHz mono PCM WAV. The API validates it, and live mode sends it to Groq Whisper. Mock mode returns a fixed sample transcript.
2. The transcript is submitted automatically unless review is enabled. The student can edit or cancel a draft. The server checks clear distress in typed replies before model access, and after transcription before ordinary roleplay generation. Audio already sent for transcription cannot be recalled.
3. Live roleplay sends the current text, up to four earlier turns and remembered commitments to Groq GPT-OSS. The server checks the result and controls safety, consent and session transitions. Mock mode uses deterministic rules. Feedback is generated locally without a separate LLM request.
4. The browser plays the configured speech output or uses an available local English voice. Recent cloud WAV clips are cached in browser memory. Replay uses that clip or device speech if the clip was evicted or failed. Facilitator speech uses a local device voice and can be replayed while roleplay remains suspended.

## Windows setup

Use Windows PowerShell from the repository root. Install Python 3.10 or later and a Node version supported by Vite 7, such as Node 22.12+ or 24. Use a recent Chrome or Edge for microphone practice. The automated browser check uses Chrome or the executable selected by the smoke test. The setup uses `npm.cmd` to avoid the PowerShell script shim.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-dev.txt
npm.cmd --prefix frontend ci
```

### Mock mode without keys

Start the backend in one terminal. The example configuration selects mock mode, and the explicit override also protects against an inherited live mode setting. `python-dotenv` is included in the backend requirements for Uvicorn’s `--env-file`.

```powershell
$env:CARESIM_TURN_PROVIDER = "mock"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --no-access-log --env-file .env.example
```

In a second terminal, run `npm.cmd --prefix frontend run dev` and open the printed loopback URL. `Invoke-RestMethod http://127.0.0.1:8000/api/health` checks the backend. Microphone capture in mock mode still exercises the browser recording path. Device speech depends on available local voices.

### Live configuration for an approved Free-tier run

Use a fresh terminal so the mock override does not take precedence. If needed, make a local copy with `if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }`. Edit the ignored `.env` locally. Enter the keys only in the backend environment or that file. Confirm model access and Free quota in both provider consoles before running.

| Backend variable | Value for live Groq dialogue and Gemini speech |
| --- | --- |
| `CARESIM_TURN_PROVIDER` | `groq` |
| `CARESIM_GROQ_FREE_TIER_CONFIRMED` | `true` |
| `GROQ_API_KEY` | Your Groq Free key |
| `GROQ_LLM_MODEL` | `openai/gpt-oss-120b` |
| `GROQ_LLM_BACKUP_MODEL` | `openai/gpt-oss-20b` |
| `GROQ_STT_MODEL` | `whisper-large-v3` in the template. `whisper-large-v3-turbo` is supported and used when omitted. |
| `CARESIM_TTS_PROVIDER` | `gemini` |
| `CARESIM_GEMINI_FREE_TIER_CONFIRMED` | `true` |
| `GEMINI_API_KEY` | Your Gemini Free project key |
| `GEMINI_TTS_VOICE` | `Gacrux` |

Use the same Uvicorn command with `--env-file .env`. The adapter uses `gemini-3.8-flash-lite-tts`. Set `CARESIM_TTS_PROVIDER=groq` for Orpheus, with `GROQ_TTS_VOICE=diana` as in the template, or `CARESIM_TTS_PROVIDER=browser` for local device speech. These two options require no Gemini key. Groq still handles live dialogue and transcription in browser voice mode. Unavailable Gemini synthesis may try Groq once. Quota refusal goes to device speech. If no device voice can play, use the visible transcript. The Free confirmation settings record the operator’s confirmation and cannot verify billing or quota.

## Usage and a six-turn cost example

The session usage endpoint at `GET /api/sessions/{id}/usage` reports provider attempts, errors, latency, reported tokens where available, submitted STT duration and submitted TTS text characters. It excludes locally rejected quota reservations and does not read provider bills. The code estimates Groq costs when sufficient usage is available and marks incomplete estimates as partial. Gemini attempts are counted, but Gemini billing tokens and costs are not calculated by the ledger.

**Actual testing spend.** The verified mock run made zero provider calls and cost $0 in API usage. Eligible live testing within Free allowances is $0 in API charges. The reported live manual testing has no billing export or measured usage attached, so its actual billed amount is unverified. No live calls were made in this review.

**Illustrative paid-rate estimate in USD.** Assume six successful student voice turns, six replies plus one opening, and sufficient time between turns to stay under request caps. Usage below is assumed, including tokens. Allow $0 for browser speech and local feedback. Assume no backup, retries, fallbacks or repeated generation from replay.

| Component | Assumed usage | Hypothetical paid amount |
| --- | --- | --- |
| GPT-OSS 120B | 6 calls, 6,000 input and 1,200 output tokens | $0.002832 at $0.33 and $0.71 per million |
| Whisper Large V3 | 6 clips × 8 seconds, 48 seconds submitted, 60 seconds billable with the 10-second minimum per clip | $0.001850 at $0.111/hour |
| Gemini 3.8 Flash-Lite TTS | 7 calls, 560 text tokens including speech instructions and 42 seconds generated audio | About $0.006580 through December 2026 at $0.50 per million text tokens and $0.0015 per 10 seconds audio |
| Groq Orpheus alternative | 7 calls, 840 submitted characters | $0.018480 at $22 per million characters |

Totals are about **$0.0113 with Gemini**, **$0.0232 with Orpheus**, or **$0.0047 with browser voice**. At Google’s published January 2027 rates, the example Gemini total is about **$0.0178**. Whisper Turbo would reduce the STT component to about $0.000667. Retries, fallback calls, talk time, token counts and quota availability affect these figures. [Groq model pricing](https://console.groq.com/docs/models) · [Groq transcription billing](https://console.groq.com/docs/speech-to-text) · [Gemini TTS pricing](https://aistudio.google.com/docs/pricing#gemini-3.8-flash-lite-tts)

## Privacy and operating limits

- Use synthetic names and scenarios. The application has no database and does not intentionally persist conversations or recordings. Session and browser state are held in memory. Session API responses specify `Cache-Control: no-store`.
- Live mode sends audio to Groq for transcription and relevant text for dialogue. Only Margaret’s lines are sent for configured cloud speech. Groq documents limited retention exceptions and configurable data controls. Gemini requests use `store: false` for interaction state. Google’s unpaid-service terms describe potential data use for improvement and human review. Provider account settings, terms and applicable region govern external handling. [Groq data controls](https://console.groq.com/docs/your-data) · [Gemini API terms](https://aistudio.google.com/docs/terms#unpaid-services)
- API keys are attached by backend adapters. Normal provider diagnostics use metadata and fixed validation identifiers. The startup commands disable Uvicorn access logging to avoid logging session IDs in request paths. Local tooling may still log operational errors, including proxy failure paths.
- Intended for single-worker loopback use through Vite’s same-origin API proxy. There is no cross-origin permission configuration or application authentication. Keep session IDs private since possession grants session access. Limits include 64 sessions, 30 turns per session, 10 minutes idle and 30 minutes absolute lifetime, 1,000 characters per turn, and 20 seconds of valid WAV audio per upload.
- The server applies bounded provider waits and local quota controls. A missing dialogue model can trigger one configured backup attempt. The browser can retry the same ID after a connection failure to retrieve an already completed turn without another LLM call. External quotas and availability are shared with other activity on the account.
- CareSim can recover on the first dialogue failure with a labelled local reply. The student's message must be recognisable in full as routine practice, or the provider must have returned a valid routine flag. In either case, a local personal safety concern blocks recovery. An unsupported model warning remains unconfirmed. If the local rules cannot establish that practice can continue, the Facilitator pauses the session without claiming the student is distressed. Recovery uses the existing session state and student evidence, discards rejected text, and cannot grant new shower consent.

## Tests and verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m compileall -q backend/app backend/tests
npm.cmd --prefix frontend run build
node frontend/tests/mock-voice-smoke.cjs
```

The browser test starts its own loopback services and uses a fake microphone and stubbed device voice. It needs Node 22+ and Chrome. If Chrome is installed away from the default location, set `$env:CARESIM_SMOKE_CHROME` to the executable path. The user’s earlier live manual testing confirmed voice interaction, memory, adaptive behaviour, consent, distress intervention, audible Facilitator messages, replay and personalised feedback.

The Phase 7 run passed all 146 backend tests with two existing dependency deprecation warnings. Dependency checking, Python compilation, the production build and mocked Chrome passed. Chrome checked feedback scrolling and focus with both motion preferences, all three live-mode disclosure variants through mocked configuration, and the existing microphone, replay and safety flows.

## Repository and remaining work

| Path | Purpose |
| --- | --- |
| `backend/app/` | API, providers, session state, safety and feedback |
| `backend/tests/` | Mocked provider and simulation regression suite |
| `frontend/src/` | Practice screens, recording, playback and optimised portrait |
| `frontend/tests/` | Mocked Chrome flow |
| `.env.example`, `PLAN.md`, `AGENTS.md` | Configuration template, verification record and project guidance |

Include the WebP and frontend lockfile in the submission. Keep the larger PNG locally as the source asset. Submit the separate demo video and one-page assignment note alongside the code. Sensitivity to phrasing, transcription accuracy, availability of installed voices, Free quotas and provider behaviour limit the prototype. Broader scenario and accessibility testing with trainers would help validate the learning experience. Any shared deployment would need an independent privacy and security review, authentication and operational safeguards.
