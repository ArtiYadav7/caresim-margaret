# CareSim — Margaret

Internship assignment for Gemini Education. Target submission by 26 December 2026. Deadline 27 December 2026.

## Architecture

FastAPI validates requests and manages bounded in-memory sessions. React handles push-to-talk recording, typed replies, playback, the transcript, the timer and session controls. The browser decodes each MediaRecorder clip to 16 kHz mono PCM WAV before multipart upload. The backend checks framing, type, size, audio and duration. Audio is handled in memory and discarded after use. Each session retains only its bounded transcript, state, feedback and aggregate usage until expiry.

Mock dialogue and a deterministic sample transcription keep local practice available without credentials. The Groq adapter uses GPT-OSS 120B with configurable 20B backup, Whisper Large V3 Turbo for transcription and Orpheus V1 English for WAV playback. Dialogue normally takes one structured chat completion with at most four earlier turns. Only a missing primary model triggers one backup attempt. The session service validates evidence and owns state transitions, applies safety overrides, and builds feedback from completed turns without a second LLM call. The browser can use a local English device voice when Groq speech is unavailable.

## Milestones and acceptance criteria

| Phase | Acceptance criteria | Status |
| --- | --- | --- |
| 1. Scaffold | Inspect toolchain, create repo guidance and dependencies, run FastAPI health endpoint, connect frontend and build it. | Complete |
| 2. Core conversation API | Verify bounded sessions, mock Margaret dialogue and memory, adaptive behaviour, consent and refusal, safety intervention, and transcript-grounded feedback. Preserve the frontend scaffold. | Complete |
| 3a. Voice practice UI | Connect the existing UI to the session API. Include push-to-talk, typed input, playback, status, transcript, timer, pause, restart, trainer support and end. | Complete |
| 3b. Provider integration | Integrate Groq for dialogue, transcription and speech, with mock verification and browser speech fallback. Track requests, duration, latency, errors and reported usage. Live testing requires separate approval. | Complete with mocks |
| 4. Reliability, voice and UI | Diagnose the reported stop, verify safe recovery and transcript review, refine voice defaults and the practice interface. | Complete with mocks |
| 5. Voice flow and formative quality | Separate feedback evidence from safety, diagnose Orpheus rejections, verify automatic voice submission and refine feedback. | Complete with mocks |
| Targeted debugging | Identify dialogue rejections, preserve safe retries, configure Whisper and verify towel-specific feedback. | Complete with mocks |
| 6. UI polish and portrait | Integrate the fictional portrait, refine welcome, practice, safety and feedback layouts, and verify the responsive browser flow. | Complete with mocks |
| 7. Engineering review | Verify privacy, local boundaries, quota handling and submission instructions, and polish feedback navigation. | Complete with mocks |
| Submission | Deliver source, a three-minute demo using fictional data, and a one-page note covering design, limitations, costs per session, and next steps. | Planned |

## Local development

From the repository root in PowerShell, start the backend.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --no-access-log --env-file .env
```

In a second terminal, start Vite and open the URL it prints.

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev
```

Use `Invoke-RestMethod http://127.0.0.1:8000/api/health` to check FastAPI and `npm.cmd run build` from `frontend` to type-check and build. Vite forwards `/api` to the local backend. Mock mode needs no credentials. Set backend variables in the server’s process environment. [The environment template](.env.example) shows the exact names and defaults.

## Phase 1 verification

- Empty Git workspace on Windows. Python 3.10.11, Node 24.19.0, npm 11.17.0 and Git 2.52.0.windows.1. PowerShell blocked the npm script shim, so use `npm.cmd`.
- `pip check`, Python compilation and `npm.cmd run build` passed.
- Uvicorn returned HTTP 200 and `{"status":"ok"}` from `/api/health`. Vite preview served the built page and returned the same response through its API proxy.
- Zero live model or audio calls. Phase 2 begins with an in-memory session and mocked providers.

## Phase 2 API

All session operations use POST. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

| Path | Behaviour |
| --- | --- |
| `/api/sessions` | Start a fresh session and return its ID and Margaret’s opening line. |
| `/api/sessions/{id}/turns` | Send `{"turn_id":"<client-generated UUID>","text":"…"}`. A duplicate ID or concurrent roleplay turn returns 409. A safety intervention returns a facilitator message and suspends the session. |
| `/api/sessions/{id}/support` | Stop roleplay immediately and refer the student to a trainer. Suspension requires an explicit new start. |
| `/api/sessions/{id}/end` | Return formative feedback with excerpts from completed student turns. A suspended session stays suspended. |
| `/api/sessions/{id}/reset` | Discard the old session and start with a new ID. Suspended sessions require the start endpoint. |

Defaults are 64 sessions, 30 turns per session, 1,000 characters per student turn, a 16 KiB turn request limit, 10 minutes of inactivity, a 30-minute absolute lifetime, and a 15-second turn deadline. Expired IDs return 404. The simulator runs locally in one worker. Session IDs grant access to their session and should be kept private.

The English-language mock uses dialogue cues and phrasing rules. Agreement requires an explicit invitation that preserves choice, trust built across turns, and offers to address warmth, privacy and slipping. A pressure or stop cue can withdraw consent. Feedback cites completed roleplay turns and excludes safety disclosures. The manual support route is available when the mock misses a cue. For possible immediate danger the facilitator directs the student to local emergency services and a trainer. [NHS urgent mental health guidance](https://www.nhs.uk/nhs-services/mental-health-services/where-to-get-urgent-help-for-mental-health/)

Install test dependencies with `.\.venv\Scripts\python.exe -m pip install -r backend/requirements-dev.txt` and run `.\.venv\Scripts\python.exe -m pytest -q`. Automated tests use mocked providers only.

Phase 2 verification on Windows passed with 37 pytest cases and two dependency deprecation warnings. `pip check`, Python compilation, and the existing frontend build also passed. No live model or audio providers were called.

## Phase 3 API

| Method and path | Behaviour |
| --- | --- |
| `GET /api/config` | Report the active provider mode before the student starts. |
| `POST /api/sessions/{id}/transcriptions` | Accept a multipart `file` containing 16 kHz mono PCM WAV, up to 20 seconds and 641,024 file bytes. Return text and measured input duration. |
| `POST /api/sessions/{id}/speech` | Render a stored Margaret reply selected by `turn_id`. Omit the ID or use null for the opening. Return WAV or 204 for browser fallback. |
| `GET /api/sessions/{id}/usage` | Return content-free usage aggregates, latency, errors, and a paid-price estimate when usage is available. |

The browser stops recording automatically after 18 seconds. Playback and capture are mutually exclusive. Pause freezes the browser’s practice timer while server expiry continues. The mock microphone flow returns the same labelled sample transcript for every valid recording. Live mode sends fictional practice audio and text to Groq. Use synthetic practice content only. Device speech availability varies by browser and operating system. [Groq data handling](https://console.groq.com/docs/your-data)

## Provider verification and pricing

- `openai/gpt-oss-120b` and `openai/gpt-oss-20b` support strict JSON Schema in Chat Completions. The app sets low reasoning effort, excludes reasoning from the response and bounds completion tokens. Published paid reference prices per million tokens are $0.33 input and $0.71 output for 120B, and $0.17 input and $0.36 output for 20B. [Structured outputs](https://console.groq.com/docs/structured-outputs) · [API parameters](https://console.groq.com/docs/api-reference) · [Model prices](https://console.groq.com/docs/models)
- `whisper-large-v3-turbo` accepts multipart WAV with English language and JSON transcription. Its paid reference price is $0.04 per audio hour with a 10-second billed minimum per request. [Speech to text](https://console.groq.com/docs/speech-to-text) · [Model prices](https://console.groq.com/docs/models)
- `canopylabs/orpheus-v1-english` accepts up to 200 characters and returns WAV. `hannah` is the selected female voice candidate. The configuration also accepts the documented `autumn`, `diana`, `austin`, `daniel`, and `troy` voices. Orpheus is a preview model with a paid reference price of $22 per million characters. Its tone and availability still need a controlled listening test. [Orpheus model and voices](https://console.groq.com/docs/text-to-speech/orpheus)
- The published Free plan lists 10 RPM and 100 RPD per selected model, plus token or audio limits. The adapter enforces local request caps and honours rate-limit cooldowns. Groq applies organization-wide limits. Check the account’s current quota and model permissions before a live run. [Groq rate limits](https://console.groq.com/docs/rate-limits)
- Usage distinguishes actual mock spend ($0), the Free plan’s $0 within quota, and a hypothetical paid-rate estimate from observed token counts, measured audio duration and submitted speech characters. Estimated costs can be partial when usage is missing or a request fails. The app cannot verify account charges or infer billing from API responses.

## Controlled live test after approval

Use a Groq Free organization, confirm model access and quota in its console, then configure the backend locally. Set `GROQ_API_KEY` in that process environment, set `CARESIM_GROQ_FREE_TIER_CONFIRMED=true`, and switch `CARESIM_TURN_PROVIDER` to `groq`. Keep the fixed speech models and default dialogue models for the first run. Start one synthetic session and check opening playback, a typed turn, a short recorded turn, a trainer stop, feedback and per-session usage. Return to mock after the smoke test. Phase 3 verification uses mocked transport only.

## Phase 3 verification

- 71 pytest cases passed, including all 37 original Phase 2 cases. Two dependency deprecation warnings remain. `pip check`, backend compilation and `npm.cmd run build` passed.
- Headless Chrome against Uvicorn and the Vite production preview passed with a fake microphone and a stubbed local browser voice. Verified opening playback initiation, replay, stop audio, mute, MediaRecorder-to-WAV upload, mock transcription, typed input, pause/resume, feedback, reset, trainer support, blocked roleplay, an explicit new session, contextual distress, and mobile-width layout.
- No live Groq calls, credentials, account charges, or external deployment were used for verification. The suitability of the selected voice and account-specific model access remain open until an approved live test.

## Phase 4 reliability and voice

- The prior generic stop message could result from an upstream HTTP or transport failure, a deadline, incomplete or malformed structured output, ungrounded evidence, a disallowed spoken reply, or a session-validation mismatch. No saved sanitized diagnostic record was available for that live turn. The regression suite reproduces the failure classes with mocks. It cannot attribute the reported live incident to one cause.
- The browser sends `recoverable: true` with each turn. If a response cannot be checked, the backend retains earlier turns, withholds the candidate, and allows one retry of the same ID and text after any cooldown. The latest committed response can be fetched with the same ID without running the model again. Repeated failure leaves end and restart available. Existing API clients that omit the flag retain the earlier suspension behavior. Manual support and genuine distress still suspend the session.
- Logs record only stage, category, upstream status, model, elapsed time and exception or validation type. Run Uvicorn with `--no-access-log` to keep session IDs out of access logs. Copy `.env.example` to `.env` only if you do not already have one. Uvicorn loads `.env` explicitly. The file is Git-ignored.
- Whisper Large V3 Turbo receives a short, fixed English prompt with Margaret’s name and the scenario. Browser capture requests noise suppression, echo cancellation and gain control. Quiet or empty WAV files are rejected before upstream use. The transcript is editable before it becomes a conversation turn. Clear danger in a transcription interrupts review and suspends the session. [Groq transcription parameters](https://console.groq.com/docs/speech-to-text)
- The template shortlists Orpheus `diana` and `autumn` for an A/B listening test against `hannah`. Groq documents voice IDs and gender. Perceived age and comfort need listening tests. `CARESIM_TTS_PROVIDER` selects `groq`, `gemini` or `browser`. Recent WAV clips are cached in browser memory and older clips replay through a device voice without another generation request. [Orpheus voice options](https://console.groq.com/docs/text-to-speech/orpheus)
- Optional Gemini 3.8 Flash-Lite TTS can be tested with `GEMINI_TTS_VOICE=Gacrux` (mature), `Achernar` (soft) or `Sulafat` (warm). It requires `CARESIM_TTS_PROVIDER=gemini`, a backend `GEMINI_API_KEY` and `CARESIM_GEMINI_FREE_TIER_CONFIRMED=true`. Google lists free standard usage and may use free-tier inputs to improve its products. The app sends only Margaret’s lines, requests stateless processing, and reports Gemini usage without an unsupported billing estimate. [Gemini speech and voices](https://aistudio.google.com/docs/speech-generation) · [Gemini pricing](https://aistudio.google.com/docs/pricing#gemini-3.8-flash-lite-tts)
- The portrait component uses a monogram until a synthetic portrait is placed at `frontend/src/assets/margaret.webp`. No resident photograph is required.

After separate approval, test two short fictional spoken turns in one Groq Free session, with a synthetic name. Compare the editable transcript against what you said, then check the stop/retry diagnostics and usage. Reuse one short Margaret line for the two Orpheus candidates and, if the Gemini project has a Free quota, one Gemini candidate. Confirm the chosen voice on the target device before recording the demo.

### Phase 4 verification

- 81 pytest tests passed, including all 71 Phase 3 tests. Two dependency deprecation warnings remain. The production build, backend compilation and `pip check` passed.
- Headless Chrome passed against the production preview and offline mock server using an isolated browser profile, a fake microphone and stubbed device speech. Checked transcript review and correction before submission, same-ID technical retry, replay, mute, pause, feedback, safety stops, new sessions, 390px layout, reduced-motion preference, and focus and accessible heading exposure for the safety screen.
- Verified environment loading with the secret-free template. No live provider requests were made. Recognition accuracy, live latency and perceived voice age still need a controlled live test.

## Phase 5 behavior

- The reported `UngroundedEvidence` could be raised for optional communication quotes or for a distress claim. The previous diagnostic could not distinguish those paths. Groq now generates dialogue and distress only. The backend independently selects verbatim educational cues and determines state and consent. A fabricated or obsolete optional assessment cannot block a safe turn or change its state. Ungrounded distress claims still withhold the response. Only completed, validated turns contribute to feedback.
- The reported Orpheus HTTP 400s establish request rejection but lack the error detail needed to identify the cause. The official endpoint, model, voice IDs, WAV response and 200-character limit match the request. The app now normalizes common punctuation and whitespace, enforces the limit on the exact submitted text and logs only allowlisted provider error hints. It does not repeat a rejected request. An identified configuration rejection bypasses Orpheus until backend restart. The audio endpoint labels the actual voice source. Recent WAV clips replay from browser memory. [Groq Orpheus API](https://console.groq.com/docs/text-to-speech/orpheus) · [Groq error responses](https://console.groq.com/docs/errors)
- Microphone recordings auto-submit once after transcription by default. Enable **Review recordings before sending** to edit or discard a draft. **Cancel recording** stops capture or pending transcription. **Clarify last recording** starts an explicit follow-up after an automatic turn. Clear distress can still stop the session before a transcript is submitted.
- Feedback distinguishes introductions, open questions, reassurance, choice, and towel-only consent using exact student excerpts. It reports completed turns, technical or early endings, and practical sample phrases. Respecting refusal remains a positive outcome.
- Synthetic portrait path is `frontend/src/assets/margaret.webp`. The profile uses the monogram when the asset is absent.

### Gemini voice configuration and next live check

After approval, verify free standard quota on the specific Gemini project and use `CARESIM_TTS_PROVIDER=gemini`, `CARESIM_GEMINI_FREE_TIER_CONFIRMED=true`, a backend-only `GEMINI_API_KEY` and `GEMINI_TTS_VOICE=Gacrux`. The configured model is `gemini-3.8-flash-lite-tts`, using stateless unary WAV generation and turn-level direction for a mature, gentle conversational voice. Existing Free Groq settings are still required for dialogue and transcription. A Gemini availability failure may try Groq once. Gemini quota refusals go directly to browser speech. Use only fictional practice content. [Gemini speech options](https://aistudio.google.com/docs/speech-generation) · [Gemini pricing and Free tier](https://aistudio.google.com/docs/pricing#gemini-3.8-flash-lite-tts)

Use one short Groq Free session to check the opening source label and two consecutive spoken turns, such as a fictional introduction followed by a towel offer. If Orpheus rejects a line, retain only the new diagnostic fields. Compare Gacrux on the same opening line in a second session only if approved and eligible. Replay once from cache and confirm that the usage counters stay unchanged.

### Phase 5 verification

- 90 pytest tests passed, including the original 81. Two dependency deprecation warnings remain. `pip check` and `npm.cmd --prefix frontend run build` passed.
- After building, run `node frontend/tests/mock-voice-smoke.cjs` from the repository root. The Chrome smoke test uses an isolated profile, alternate loopback ports, fake microphone audio, and stubbed device speech. It covers single automatic submission, cancellation, optional transcript review, same-ID recovery, feedback, trainer referral, mobile layout and accessibility focus. The script reads the secret-free environment template and blocks external browser hosts.
- No live provider calls were made. The underlying Orpheus rejection, account-specific Free eligibility, recognition accuracy and voice suitability still require controlled live verification.

## Post-Phase 5 debugging

The two reported HTTP 200 responses failed local dialogue validation. The original combined check covered empty text, over 200 characters, internal or AI phrases, square or angle brackets, leading affirmatives and permission phrases. Word boundaries prevented many substring matches but ignored negation in “don't go ahead” and treated an affirmative acknowledgement of fear as permission. The narrow towel exception depended on a recognised student offer. The previous logs cannot identify the rejected text or exact rule.

- Diagnostics now include a fixed rule name for UnsafeDialogue. Possible values are `empty_reply`, `reply_too_long`, `internal_instructions`, `markup`, `ambiguous_affirmation` and `permission_to_proceed`. No prompt, reply or transcript is logged.
- Whitespace and a small list of leading stage cues are removed. A leading acknowledgement can be dropped before a clear refusal or concern. The full response is checked for permission and prompt disclosures. The prompt still targets under 200 characters. Replies up to the existing 360-character spoken-text limit can pass without truncation. Orpheus still enforces 200 characters and can fall back to the browser. Gemini model, Gacrux and speaking directions are unchanged.
- The single user-initiated retry keeps the same ID, text, history and state and requests a shorter fresh response. Rejected replies never enter history. Genuine student distress takes priority. Refusals and common expressions of hesitation prevent a new agreement. Towel offers count as a choice specific to the towel and cannot supply the shower choice requirement.
- Set `GROQ_STT_MODEL=whisper-large-v3` for the next accuracy check. Omitting it retains `whisper-large-v3-turbo`. English, temperature zero and a short static vocabulary prompt guide recognition. The transcript remains verbatim. The regular dialogue request can ask for clarification. Automatic submission and optional review are unchanged. Paid reference estimates use $0.111/hour for V3 or $0.04/hour for Turbo with a 10-second minimum. [Groq speech-to-text parameters and rates](https://console.groq.com/docs/speech-to-text)

### Controlled checks after approval

1. With existing Free Groq settings, set `$env:CARESIM_TTS_PROVIDER = "browser"` in a fresh PowerShell terminal before launching the backend as above. Use typed input only. Cloud speech is disabled, and the browser uses an available local voice or text. Try a fictional greeting, a question about slipping and “Would a warm towel help you feel more comfortable?” Check feedback and confirm only LLM requests appear in session usage.
2. For one recorded check, set `$env:GROQ_STT_MODEL = "whisper-large-v3"` and restart the backend. Enable review and say “How are you feeling about the shower? Are you worried about slipping?” Inspect the draft and discard it to avoid another LLM call. Close the temporary terminal and restart normally to restore the configured Gemini voice.
3. If a turn fails, retain only the sanitized category, validation type and rule. Retry at most once. Live recognition, the original trigger and live retry effectiveness remain unverified.

### Verification

124 mocked pytest cases passed, including the original 90 and an eight-turn conversation followed by a safety stop. Two dependency deprecation warnings remain. The frontend production build and `pip check` passed. No live inference, transcription or speech calls were made.

## Final safety fix

The reported two-sentence disclosure returned no finding in either local detector before the fix. The deterministic patterns required specific wording. The mock contextual pattern expected a single clause. The live provider's original assessment is unavailable. The existing UI and suspension path already handled a safety result.

Typed input and completed transcriptions now pair present first-person distress with a request to stop or seek trainer support within the same message, before roleplay generation. Quoted, reported and hypothetical examples remain separate. Immediate danger takes priority. The facilitator acknowledges distress and recommends the trainer. The suspended session cannot resume or reset. A new session requires an explicit start. Feedback excludes the disclosure and identifies a safety stop even after a pending technical retry.

146 mocked tests passed, including all 124 previous cases. Two dependency warnings remain. The production build, `pip check` and headless Chrome smoke test passed. The exact typed disclosure showed the facilitator and removed input. No live provider calls were made.

For a controlled check after approval, restart the backend, use browser voice and type the regression statement without surrounding quotes. Confirm the LLM request count stays unchanged, input disappears, and feedback reports the safety stop without evaluating the disclosure. Start a new session explicitly to resume practice.

## Facilitator audio

The safety handlers cleared Margaret's playback and displayed the Facilitator message without starting speech. Confirmed stops now cancel Margaret's playback and announce the safety message once per session when unmuted. The safety panel offers replay, stop and mute using a local English browser voice. The safety text stays visible if synthesis is unavailable. Playing the notice does not make a speech API request or alter the session state.

All 146 backend tests passed with two existing dependency warnings. The frontend production build and mocked Chrome smoke test passed. Chrome verified cancellation before the Facilitator spoke, one automatic announcement, replay, mute, visible fallback without synthesis and zero speech API requests. Actual device voice output was not tested.

## Phase 6 UI polish and portrait

- Converted the supplied 1254 × 1254 fictional PNG with the installed FFmpeg to a 768 × 768 WebP. The original is retained at 2,551,562 bytes. The served portrait is 89,358 bytes, about 96.5% smaller. The square layout preserves the full image and includes descriptive alt text, AI disclosure and a monogram fallback.
- Refined the cream and sage layouts for welcome, practice, safety and feedback. The welcome identifies the simulator and explains communication, consent and dignity. Practice gives the microphone and live status more prominence, keeps Margaret’s profile in view alongside the conversation on desktop, and limits transcript height. Feedback keeps the existing assessments, actual excerpts and examples.
- All 146 backend regression tests passed with two existing dependency deprecation warnings.
- The frontend production build emitted the WebP asset. Mocked Chrome passed portrait loading and fallback, welcome objectives, practice controls, safety suspension, Facilitator playback and replay, and transcript evidence in feedback. It also checked 390 px layouts, safety focus and reduced motion. Browser verification used fake microphone input and stubbed device speech.

## Phase 7 submission review

- Feedback focuses and scrolls to its heading with immediate scrolling under reduced motion. The welcome portrait is capped at 288 px on wider screens. Mode-specific disclosures describe Groq transcription and dialogue, the configured speech route, and the Gemini and device fallback paths.
- Reviewed request size and audio format limits, session isolation and expiry, loopback proxy and CORS assumptions, diagnostics, provider timeouts, idempotency, quota cooldowns, bounded retries and replay. The frontend source and build contain neither provider credential variable names nor provider endpoint URLs. Normal diagnostics use fixed categories and metadata. The documented launch disables access logs because their paths can contain session IDs.
- The repository has no tracked files or reachable commits. A signature scan of submission candidate text found no credential matches. Verified ignore rules for secrets, environments, dependencies, generated outputs, caches and temporary files. Retained the optimised WebP for submission and excluded the original PNG from Git without removing it locally.
- Added Windows setup, architecture, synthetic-data and provider privacy notes, and six-turn cost assumptions to README.md. Existing runtime requirements already contain python-dotenv. The application does not read billing records. Paid examples are hypothetical and the reported live testing was not repeated.
- 146 regression tests passed with two existing dependency warnings. Pip check, Python compilation and the production build passed. Mocked Chrome passed the full voice and safety flow, feedback focus and both scroll modes, and all provider notice variants.

## Demo dialogue validation follow-up

- Both reported HTTP 200 responses hit the ambiguous affirmation rule. The guard checked leading affirmatives and standalone affirmative clauses. It lacked a recall scope, and its towel exception only considered the current turn. The rejected text is unavailable, so the exact branch and wording of those responses remain unknown.
- Scoped recall, recognition and comfort acknowledgements can pass without a leading affirmative. Explicit towel acceptance remains separate from shower consent. Whole-reply permission checks, refusal and withdrawal still apply. Politeness, memory and mixed towel invitations cannot produce new shower agreement.
- The one explicit retry can use a labelled local recall reply when ambiguous affirmation recurs, the provider explicitly reports no distress, and a narrow memory question matches a grounded prior offer. Rejected text is discarded and there is no third LLM call. Other retry failures keep the existing technical path. Distress interventions retain priority.
- 168 backend tests passed with two existing dependency warnings. The mocked demo passed respectful introduction, towel offer, recall, forceful communication, apology and deterministic distress suspension, including the retry recovery path. The frontend production build and mocked Chrome regression suite passed. Live dialogue has yet to be reverified.

## General dialogue recovery

- The remaining `UngroundedEvidence` was on the separate provider distress path, which verifies the quoted evidence against the current student turn. Educational evidence stays local. The old generic validation logs and unavailable live responses cannot establish which constraints failed in the other two responses.
- Parse and validate provider safety independently before reading Margaret’s reply. Valid current distress still suspends immediately when reply data is malformed. Diagnostics identify allowlisted fields and constraints, including the level/evidence consistency rule, without logging provider text or student input.
- After the existing same-ID retry, failed live dialogue can use the shared deterministic scenario engine. Continuation requires a valid clear assessment or a fully recognised routine turn during an outage, with no unresolved safety claim. Local recovery records the completed turn once, labels the reply, preserves provider failure accounting, and cannot create new shower consent. Unresolved safety suspends with technical feedback and no grade for the failed turn.
- Added fault injection across a multi-turn session, including the fourth turn, plus independent distress, consent withdrawal, idempotency, grounding and safety-uncertainty cases. Towel recall comes from student offers. Unsupported common towel colours are removed from live replies and the prompt discourages unsupported details.
- Final verification passed 181 backend tests with two existing dependency deprecation warnings, the frontend production build and mocked Chrome including the local recovery label. No live calls were made. Repeat the full live demo and a separate distress stop before treating the fix as verified with live providers.

## Speaker attribution and first-failure continuity

- Compared the working tree with the initial committed release. Both let a verbatim current excerpt confirm the model's distress classification even when the excerpt was addressed to Margaret. The previous recovery change kept that confirmation path and still required a manual retry before a local reply. The supplied diagnostics identify separate rejected responses and cannot establish which response produced the spoken intervention.
- The provider now returns dialogue and an advisory check-in flag. Live generation no longer requests a distress excerpt. Legacy excerpts are retained only as advisory compatibility test inputs. The server checks personal distress independently from the dialogue result. Uncertainty has neutral Facilitator wording and technical feedback.
- Recognised routine dialogue can use the deterministic engine on the first provider failure, without a second generation request. The same turn ID, session state and grounded feedback rules apply. Connection retries use that ID to retrieve an already committed reply. Local recovery cannot create new shower consent.
- Fault injection uses the exact reported forceful fourth turn with a grounded but misattributed quote, a fabricated excerpt, an advisory flag and malformed JSON. In each case the exercise continues through apology, respected refusal and normal grounded feedback. The separate safety flow checks trainer support with malformed responses and service outages.
- A direct request for the trainer stops practice locally with neutral support wording if the student has not disclosed distress. Clear distress and danger take priority. Final verification passed 191 backend tests with two existing dependency warnings, the frontend production build, and mocked Chrome. Chrome ran the six-turn demo through normal feedback, replayed a committed turn after a simulated lost response, and verified that the separate distress script spoke the Facilitator notice once. Live verification is pending.

## Conversational quality review

- Local recovery answers the current comfort offer and reserves old offers for relevant recall or a shower invitation. The Groq context includes the latest student quote for each available accommodation. A scoped recall answer that misses an available detail uses the labelled local reply. An in-character confirmation question can keep the generated wording when it mentions the recorded detail.
- Recognise spoken autonomy and explicit postponement as grounded consent feedback. Neither grants shower permission. Comfort-only affirmations now include preference questions and brief polite follow-ups. Mixed and coercive invitations stay subject to the existing consent checks.
- Verification passed all 221 backend tests with two existing dependency warnings, the frontend production build, and mocked Chrome through normal feedback and a separate spoken trainer intervention. No live calls were made.

## Advisory validation and microphone continuity

- The reported `rule=check_in` identifies a parsed advisory flag that the former adapter converted to `InvalidField`. The recovery guard then paused if its strict routine-turn recogniser could not affirm the input. The failed transcript and dialogue remain unavailable.
- Log a valid check-in separately from a malformed, missing or unexpected advisory. Invalid advisories and malformed dialogue provide no new evidence of personal distress. Independent backend checks still handle danger, distress and explicit trainer requests. An unresolved valid advisory or an independent concern still prompts a neutral safety pause. An unclassifiable protocol failure without a safety finding uses a technical stop and technical feedback.
- Whole-turn recovery now recognises common microphone phrasing, fillers and run-on routine clauses, and uses recorded student offers to recognise short comfort follow-ups. Every substantive fragment must still be recognised when there is no valid routine flag. Invalid replies stay out of history and safe recovery uses the existing same-ID commit path.
- Verification passed 243 backend tests with two existing dependency warnings, the production build and mocked Chrome. Fault injection included microphone transcription and a malformed or valid advisory following successful recall. No live provider requests were made.
