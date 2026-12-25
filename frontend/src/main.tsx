import { ArrowRight, HeartHandshake, LockKeyhole, MessageCircle, Mic, Pause, PhoneOff, Play, RotateCcw, Send, ShieldCheck, Square, Volume2, VolumeX } from "lucide-react";
import { StrictMode, useEffect, useRef, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import {
  ApiError, errorText, getConfig, post, sessionPath, transcribe,
  type Feedback, type Mode, type Safety, type Session, type SessionStart, type Turn,
} from "./api";
import { usePlayback } from "./playback";
import { ProfilePortrait } from "./ProfilePortrait";
import { canRecord, microphoneError, record, type Capture } from "./recording";
import "./styles.css";

type Phase = "idle" | "starting" | "requesting_mic" | "listening" | "transcribing" | "thinking" | "ending" | "stopping";
type Message = { id: string; speaker: "Student" | "Margaret" | "Facilitator"; text: string; turnId?: string | null };
type RetryTurn = { id: string; input: string; after: number; exhausted: boolean };
const phaseLabel: Record<Phase, string> = {
  idle: "", starting: "Starting session…", requesting_mic: "Waiting for microphone permission…",
  listening: "Listening…", transcribing: "Transcribing…", thinking: "Margaret is thinking…",
  ending: "Preparing feedback…", stopping: "Stopping the session…",
};
const outcomeLabel: Record<Feedback["outcome"], string> = {
  refusal_respected: "You respected Margaret’s refusal",
  voluntary_agreement: "Margaret agreed voluntarily",
  consent_withdrawn: "Margaret withdrew consent",
  no_agreement: "The session ended without shower agreement",
  safety_stop: "The session stopped for support",
};
const assessmentLabel: Record<Feedback["items"][number]["assessment"], string> = {
  strength: "Strength", mixed: "Strength and room to practise",
  needs_practice: "Room to practise", insufficient_evidence: "Insufficient evidence",
};
const completionLabel: Record<Feedback["completion"], string> = {
  ended: "Practice reflection",
  incomplete: "Practice incomplete",
  technical_interruption: "Practice interrupted",
  safety_stop: "Practice stopped for support",
};

function App() {
  const [mode, setMode] = useState<Mode | null>(null);
  const [speechProvider, setSpeechProvider] = useState<"gemini" | "browser">();
  const [connection, setConnection] = useState("Connecting to the simulator…");
  const [attempt, setAttempt] = useState(0);
  const [session, setSession] = useState<Session | null>(null);
  const [transcript, setTranscript] = useState<Message[]>([]);
  const [text, setText] = useState("");
  const [review, setReview] = useState(false);
  const [reviewRecordings, setReviewRecordings] = useState(false);
  const [lastRecording, setLastRecording] = useState("");
  const [retry, setRetry] = useState<RetryTurn | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [safety, setSafety] = useState<Safety | null>(null);
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const [problem, setProblem] = useState("");
  const [muted, setMuted] = useState(false);
  const [now, setNow] = useState(Date.now);
  const [stopUnconfirmed, setStopUnconfirmed] = useState(false);
  const [pauseStarted, setPauseStarted] = useState<number | null>(null);
  const [pausedMillis, setPausedMillis] = useState(0);
  const pending = useRef<AbortController | null>(null);
  const voiceCancelable = useRef(false);
  const capture = useRef<Capture | null>(null);
  const safetyHeading = useRef<HTMLHeadingElement>(null);
  const feedbackHeading = useRef<HTMLHeadingElement>(null);
  const transcriptList = useRef<HTMLOListElement>(null);
  const followTranscript = useRef(true);
  const replyInput = useRef<HTMLTextAreaElement>(null);
  const playbackMuted = useRef(false);
  const announcedSafetySession = useRef<string | null>(null);
  const playback = usePlayback(speechProvider === "browser");
  const canUseMic = canRecord();

  useEffect(() => {
    const controller = new AbortController();
    void getConfig(controller.signal).then(result => {
      if (controller.signal.aborted) return;
      setMode(result.simulation_mode);
      setSpeechProvider(result.tts_provider);
      setConnection("");
    }).catch(() => {
      if (!controller.signal.aborted) setConnection("Server unavailable. Start FastAPI and retry.");
    });
    return () => controller.abort();
  }, [attempt]);

  const activeSession = session?.state === "active" && !safety;
  const paused = pauseStarted !== null;
  useEffect(() => {
    if (!activeSession || paused) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [activeSession, paused]);
  useEffect(() => {
    if (safety) safetyHeading.current?.focus();
  }, [safety]);
  useEffect(() => {
    if (!feedback || !feedbackHeading.current) return;
    const heading = feedbackHeading.current;
    heading.focus({ preventScroll: true });
    heading.scrollIntoView({
      block: "start",
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
    });
  }, [feedback]);
  useEffect(() => {
    const list = transcriptList.current;
    if (list && followTranscript.current) list.scrollTop = list.scrollHeight;
  }, [transcript.length]);
  useEffect(() => {
    if (review && phase === "idle") replyInput.current?.focus();
  }, [review, phase]);
  useEffect(() => () => {
    pending.current?.abort();
    capture.current?.cancel();
  }, []);

  function begin(next: Phase) {
    voiceCancelable.current = false;
    pending.current?.abort();
    capture.current?.cancel();
    capture.current = null;
    const controller = new AbortController();
    pending.current = controller;
    setPhase(next);
    setProblem("");
    return controller;
  }

  function finish(controller: AbortController) {
    if (pending.current === controller) {
      voiceCancelable.current = false;
      pending.current = null;
      capture.current = null;
      setPhase("idle");
    }
  }

  function announceSafety(stopped: Session, notice: Safety) {
    playback.clear();
    setSafety(notice);
    if (announcedSafetySession.current === stopped.session_id) return;
    announcedSafetySession.current = stopped.session_id;
    if (!playbackMuted.current) playback.playFacilitator(notice.message);
  }

  async function start(restart = false) {
    if (!mode || stopUnconfirmed || pending.current) return;
    const controller = begin("starting");
    playback.clear();
    try {
      let opened: SessionStart;
      if (restart && session && session.state !== "suspended") {
        try {
          opened = await post(sessionPath(session, "/reset"), controller.signal);
        } catch (error) {
          if (!(error instanceof ApiError) || error.status !== 404) throw error;
          opened = await post("/api/sessions", controller.signal);
        }
      } else {
        opened = await post("/api/sessions", controller.signal);
      }
      if (controller.signal.aborted) return;
      setSession(opened);
      setNow(Date.now());
      setPauseStarted(null);
      setPausedMillis(0);
      setSafety(null);
      setFeedback(null);
      setText("");
      setReview(false);
      setLastRecording("");
      setRetry(null);
      followTranscript.current = true;
      setTranscript([{ id: "opening", speaker: "Margaret", text: opened.reply, turnId: null }]);
      if (!playbackMuted.current) void playback.play(opened, { turnId: null, text: opened.reply });
    } catch (error) {
      if (!controller.signal.aborted) setProblem(errorText(error, "Could not start the session. Try again."));
    } finally {
      finish(controller);
    }
  }

  async function sendTurn(current: Session, input: string, turnId: string, controller: AbortController) {
    if (controller.signal.aborted) return;
    setPhase("thinking");
    const result = await post<Turn>(sessionPath(current, "/turns"), controller.signal, {
      turn_id: turnId, text: input, recoverable: true,
    });
    if (controller.signal.aborted) return;
    setSession(result);
    setText("");
    setReview(false);
    setRetry(null);
    if (result.safety) {
      announceSafety(result, result.safety);
      setTranscript(previous => [...previous, { id: turnId, speaker: "Facilitator", text: result.reply }]);
      return;
    }
    setTranscript(previous => [
      ...previous,
      { id: turnId + "-student", speaker: "Student", text: input },
      { id: turnId, speaker: "Margaret", text: result.reply, turnId },
    ]);
    if (!playbackMuted.current) void playback.play(result, { turnId, text: result.reply });
  }

  async function sendTyped(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const input = text.trim();
    if (!input || retry) return;
    await submitTurn({ id: crypto.randomUUID(), input, after: 0, exhausted: false });
  }

  async function submitTurn(turn: RetryTurn) {
    if (!session || !activeSession || phase !== "idle" || pending.current || paused || turn.exhausted || turn.after > Date.now()) return;
    playback.stop();
    const controller = begin("thinking");
    await runTurn(session, turn, controller);
  }

  async function runTurn(current: Session, turn: RetryTurn, controller: AbortController) {
    try {
      await sendTurn(current, turn.input, turn.id, controller);
    } catch (error) {
      if (!controller.signal.aborted) {
        const code = error instanceof ApiError ? error.code : undefined;
        if (!(error instanceof ApiError) || ["turn_retry_available", "retry_exhausted", "turn_in_progress"].includes(code ?? "")) {
          setRetry({ ...turn, exhausted: code === "retry_exhausted",
            after: Date.now() + (error instanceof ApiError ? error.retryAfter * 1000 : 0) });
        }
        setProblem(errorText(error, "The connection was interrupted. Retry the same turn to avoid sending it twice."));
      }
    } finally {
      finish(controller);
    }
  }

  async function sendRecording(current: Session, audio: Blob, controller: AbortController) {
    try {
      const result = await transcribe(current, audio, controller.signal);
      if (!controller.signal.aborted) {
        if ("safety" in result) {
          setSession(result);
          announceSafety(result, result.safety);
          setText("");
          setReview(false);
          setRetry(null);
          setTranscript(previous => [...previous, {
            id: crypto.randomUUID(), speaker: "Facilitator", text: result.safety.message,
          }]);
        } else {
          const input = typeof result.text === "string" ? result.text.trim() : "";
          if (!input || input.length > 1000) {
            setProblem("No usable speech was detected. Record again or type your reply.");
          } else if (reviewRecordings) {
            setText(input);
            setReview(true);
          } else {
            voiceCancelable.current = false;
            setLastRecording(input);
            await runTurn(current, { id: crypto.randomUUID(), input, after: 0, exhausted: false }, controller);
          }
        }
      }
    } catch (error) {
      if (!controller.signal.aborted) setProblem(errorText(error, "Could not complete the recording. Try typing your reply."));
    } finally {
      finish(controller);
    }
  }

  async function microphone() {
    if (phase === "listening") {
      capture.current?.send();
      return;
    }
    if (phase === "requesting_mic") {
      cancelRecording();
      return;
    }
    if (!session || !activeSession || phase !== "idle" || !canUseMic || pending.current || paused || retry) return;
    playback.stop();
    const controller = begin("requesting_mic");
    voiceCancelable.current = true;
    try {
      const opened = await record(
        controller.signal,
        () => setPhase("transcribing"),
        audio => void sendRecording(session, audio, controller),
        message => {
          setProblem(message);
          finish(controller);
        },
      );
      if (!opened || controller.signal.aborted) return;
      capture.current = opened;
      setPhase("listening");
    } catch (error) {
      if (!controller.signal.aborted) setProblem(microphoneError(error));
      finish(controller);
    }
  }

  function cancelRecording() {
    const controller = pending.current;
    if (!controller || !voiceCancelable.current) return;
    controller.abort();
    finish(controller);
  }

  async function requestSupport() {
    if (!session || phase === "stopping") return;
    const controller = begin("stopping");
    playback.clear();
    setText("");
    setReview(false);
    setRetry(null);
    setStopUnconfirmed(true);
    setSafety({
      reason: "manual_stop", message: "Roleplay is paused. Please contact your trainer.", provider_issue: null,
    });
    try {
      const stopped = await post<Session & { safety: Safety }>(sessionPath(session, "/support"), controller.signal);
      if (controller.signal.aborted) return;
      setSession(stopped);
      announceSafety(stopped, stopped.safety);
      setStopUnconfirmed(false);
    } catch (error) {
      if (!controller.signal.aborted) {
        if (error instanceof ApiError && error.status === 404) {
          setSession({ ...session, state: "suspended" });
          setStopUnconfirmed(false);
        }
        setProblem(errorText(error, "Could not confirm the stop with the server. Roleplay is paused in this browser."));
      }
    } finally {
      finish(controller);
    }
  }

  async function end() {
    if (!session || stopUnconfirmed || phase !== "idle" || pending.current) return;
    const controller = begin("ending");
    if (!safety) playback.clear();
    try {
      const result = await post<Session & { feedback: Feedback }>(sessionPath(session, "/end"), controller.signal);
      if (controller.signal.aborted) return;
      setSession(result);
      setFeedback(result.feedback);
      setText("");
      setRetry(null);
      setReview(false);
    } catch (error) {
      if (!controller.signal.aborted) setProblem(errorText(error, "Could not load feedback. Try again."));
    } finally {
      finish(controller);
    }
  }

  function toggleMute() {
    const next = !playbackMuted.current;
    playbackMuted.current = next;
    setMuted(next);
    if (next) playback.stop();
  }

  function togglePause() {
    const time = Date.now();
    if (pauseStarted !== null) {
      setPausedMillis(previous => previous + time - pauseStarted);
      setNow(time);
      setPauseStarted(null);
      return;
    }
    playback.stop();
    pending.current?.abort();
    if (pending.current) finish(pending.current);
    setPauseStarted(time);
  }

  function replay(message: Message) {
    if (session && activeSession && !paused && phase === "idle" && !muted && message.turnId !== undefined) {
      void playback.play(session, { turnId: message.turnId, text: message.text });
    }
  }

  const elapsed = session ? Math.max(0, Math.floor(
    ((pauseStarted ?? (activeSession ? now : Date.parse(session.updated_at)))
      - Date.parse(session.created_at) - pausedMillis) / 1000,
  )) : 0;
  const timer = Math.floor(elapsed / 60) + ":" + String(elapsed % 60).padStart(2, "0");
  const status = phaseLabel[phase] || (playback.speaking ? "Speaking…" : activeSession
    ? paused ? "Practice paused" : retry ? "Waiting for recovery" : review ? "Review your recording" : "Ready for your reply"
    : "");
  const locked = phase !== "idle";
  const micAction = phase === "listening" ? "Stop recording" : phase === "requesting_mic" ? "Cancel microphone" : "Start recording";

  return (
    <main className="mx-auto max-w-6xl px-4 py-5 sm:px-8 sm:py-8">
      <header className="masthead mb-5 flex flex-wrap items-center justify-between gap-3 sm:mb-7">
        <div className="flex items-center gap-3">
          <span className="brand-mark"><HeartHandshake aria-hidden="true" size={22} /></span>
          <div className="text-lg font-semibold leading-tight">CareSim
            <span className="block text-xs font-medium text-[#4d5b51]">Gemini Education</span>
          </div>
        </div>
        {mode && <span className="mode-label">{mode === "mock" ? "Local mock mode" : "Live Groq mode"}</span>}
      </header>

      <div className={"practice-layout " + (session ? "in-session" : "welcome-layout")}>
        <section aria-labelledby="scenario" className="profile-panel">
          <div className="profile-intro">
            <ProfilePortrait />
            <div>
              {session ? <h1 id="scenario" className="display-title">Margaret</h1>
                : <h2 id="scenario" className="display-title">Meet Margaret</h2>}
              <p className="mt-1 text-sm font-medium">82 years old · Fictional resident</p>
              <p className="mt-1 text-sm">Mild memory loss</p>
            </div>
          </div>
          <p className="leading-relaxed">
            Margaret likes a quiet morning with a cup of tea. Today she’s reluctant to shower. Give her time
            to tell you what’s worrying her and let her decide what happens next.
          </p>
          {session && <p className="profile-reminder">A respectful refusal is a valid outcome.</p>}
          {mode && <div className="privacy-note"><LockKeyhole aria-hidden="true" size={16} className="mt-1 shrink-0" /><p>
            {mode === "groq"
              ? "Live mode sends fictional practice audio and text to Groq."
                + (speechProvider === "gemini"
                  ? " For Margaret’s voice, the app sends her lines to Gemini and may try Groq speech if Gemini is unavailable."
                  : speechProvider === "browser"
                    ? " Margaret’s voice uses on-device browser speech when available."
                    : " Groq also receives Margaret’s lines for speech synthesis.")
                + (speechProvider === "browser" ? "" : " On-device browser speech is available as a fallback.")
                + " Use synthetic practice content only."
              : "Mock practice stays local. Recordings produce a fixed sample transcript, and playback uses an available device voice. Use synthetic practice content only."}
          </p></div>}
        </section>

        {!session && <section aria-labelledby="welcome-title" className="panel objectives">
          <p className="eyebrow">AI-powered training simulator</p>
          <h1 id="welcome-title" className="display-title hero-title">Practise care communication</h1>
          <p className="intro-copy">Help Margaret decide what feels comfortable and safe. Speak or type a reply, then review your communication, consent and dignity feedback.</p>
          <div className="flex flex-wrap items-center gap-3">
            <button className="primary" type="button" disabled={!mode || locked} onClick={() => void start()}>
              {phase === "starting" ? "Starting…" : "Start practice session"} <ArrowRight size={18} aria-hidden="true" />
            </button>
            {!mode && connection.startsWith("Server unavailable") && (
              <button type="button" onClick={() => {
                setConnection("Connecting to the simulator…");
                setAttempt(value => value + 1);
              }}>Retry connection</button>
            )}
          </div>
          {connection && <p role="status" className="mt-3 text-sm">{connection}</p>}
          <h2 className="section-title">Learning objectives</h2>
          <ul className="objective-list">
            <li><MessageCircle aria-hidden="true" /><div><strong>Communication</strong><p>Ask an open question and give Margaret time to answer.</p></div></li>
            <li><ShieldCheck aria-hidden="true" /><div><strong>Consent</strong><p>Offer a choice, respect a refusal and stop if she changes her mind.</p></div></li>
            <li><HeartHandshake aria-hidden="true" /><div><strong>Dignity</strong><p>Attend to warmth, privacy and Margaret’s fear of slipping.</p></div></li>
          </ul>
        </section>}
        {session && <section aria-labelledby="practice" className="panel min-w-0">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 id="practice" className="display-title">Practice conversation</h2>
              <p className="mt-1 text-sm text-[#4d5b51]">Elapsed time <span className="time-label ml-1">{timer}</span></p>
            </div>
            {activeSession && <button className="support" type="button" onClick={() => void requestSupport()}>
              <PhoneOff aria-hidden="true" size={17} /> Stop and request trainer support
            </button>}
          </div>
          {(status || (playback.hint && !muted)) && <div className="voice-status flex-wrap" role="status"
            data-state={phase === "idle" && playback.speaking ? "speaking" : phase}>
            {status && <span aria-hidden="true" className={"wave " + (phase === "listening" || playback.speaking ? "wave-active" : "")}>
              <i /><i /><i /><i /><i />
            </span>}
            {status}
            {playback.hint && !muted && <span className="mode-label ml-auto">{playback.hint}</span>}
          </div>}

          {safety && <section aria-labelledby="safety-heading" className="safety-panel">
            <h3 tabIndex={-1} ref={safetyHeading} id="safety-heading" className="text-lg font-semibold">
              Session stopped
            </h3>
            <p>{safety.message}</p>
            <div className="mt-2 flex flex-wrap gap-2">
              <button type="button" disabled={muted || stopUnconfirmed || playback.speaking}
                onClick={() => playback.playFacilitator(safety.message)}>
                <Volume2 size={17} aria-hidden="true" /> Replay safety message
              </button>
              <button type="button" aria-pressed={muted} onClick={toggleMute}>
                {muted ? <VolumeX size={17} aria-hidden="true" /> : <Volume2 size={17} aria-hidden="true" />} Mute
              </button>
              {playback.speaking && <button type="button" onClick={playback.stop}>
                <Square size={16} aria-hidden="true" /> Stop audio
              </button>}
            </div>
            {safety.provider_issue === "rate_limited" && <p>Groq has reached its request limit. Allow the quota to reset before a new session.</p>}
            {stopUnconfirmed && <button type="button" onClick={() => void requestSupport()} disabled={phase === "stopping"}>
              Retry trainer support stop
            </button>}
          </section>}

          {transcript.length > 0 && <ol ref={transcriptList} aria-label="Conversation transcript"
            aria-live="polite" aria-relevant="additions" tabIndex={0}
            onScroll={event => {
              const list = event.currentTarget;
              followTranscript.current = list.scrollHeight - list.clientHeight - list.scrollTop < 48;
            }}
            className="transcript max-h-96 overflow-y-auto">
            {transcript.map(message => <li key={message.id} className={"message bubble " + message.speaker.toLowerCase()}>
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold">{message.speaker}</span>
                {activeSession && message.turnId !== undefined && <button
                  className="replay" type="button" aria-label="Replay Margaret’s reply"
                  disabled={locked || muted || paused} onClick={() => replay(message)}>
                  <Volume2 aria-hidden="true" size={16} /> Replay
                </button>}
              </div>
              <p className="whitespace-pre-wrap break-words">{message.text}</p>
            </li>)}
          </ol>}

          {problem && <div className="technical-panel">
            <p role="alert"><strong>Needs attention</strong><br />{problem}</p>
            {retry && !retry.exhausted && <button type="button" disabled={locked || paused || now < retry.after}
              onClick={() => void submitTurn(retry)}>
              {now < retry.after ? "Retry available in " + Math.ceil((retry.after - now) / 1000) + "s" : "Retry reply"}
            </button>}
          </div>}
          {activeSession && <div className="voice-controls space-y-3">
            <div className="flex flex-wrap gap-2">
              <button className="primary microphone" type="button" onClick={() => void microphone()}
                disabled={paused || !!retry || !canUseMic || (locked && phase !== "listening" && phase !== "requesting_mic")}>
                {phase === "listening" ? <Square size={17} aria-hidden="true" /> : <Mic size={17} aria-hidden="true" />}
                {micAction}
              </button>
              {(phase === "listening" || phase === "transcribing") && <button type="button" onClick={cancelRecording}>
                Cancel recording
              </button>}
              <button type="button" aria-pressed={muted} onClick={toggleMute}>
                {muted ? <VolumeX size={17} aria-hidden="true" /> : <Volume2 size={17} aria-hidden="true" />} Mute
              </button>
              {playback.speaking && <button type="button" onClick={playback.stop}>
                <Square size={16} aria-hidden="true" /> Stop audio
              </button>}
              <button type="button" onClick={togglePause}
                disabled={locked && phase !== "listening" && phase !== "requesting_mic"}>
                {paused ? <Play size={16} aria-hidden="true" /> : <Pause size={16} aria-hidden="true" />}
                {paused ? "Resume practice" : "Pause practice"}
              </button>
            </div>
            <p className="text-xs text-[#4d5b51]">
              {canUseMic ? "Press once to record and again to stop. Recording ends automatically after 18 seconds."
                : "Microphone recording is unavailable in this browser. You can type your reply."}
            </p>
            {canUseMic && <label className="inline-flex min-h-11 items-center gap-2 text-sm">
              <input type="checkbox" className="size-4 accent-[#355b47]" checked={reviewRecordings}
                disabled={locked || !!retry} onChange={event => setReviewRecordings(event.target.checked)} />
              Review recordings before sending
            </label>}
            <form onSubmit={event => void sendTyped(event)} className="space-y-2">
              <label htmlFor="student-reply" className="block text-sm font-medium">{review ? "Review and edit your transcript" : "Type your reply"}</label>
              <textarea id="student-reply" ref={replyInput} rows={2} maxLength={1000} value={text} disabled={locked || paused || !!retry}
                onChange={event => setText(event.target.value)} />
              <button type="submit" disabled={locked || paused || !!retry || !text.trim()}><Send size={16} aria-hidden="true" /> Send reply</button>
              {review && <button className="ml-2" type="button" disabled={locked || paused || !!retry}
                onClick={() => { setText(""); setReview(false); }}>Discard transcript</button>}
              {lastRecording && !review && <button className="ml-2" type="button" disabled={locked || paused || !!retry}
                onClick={() => {
                  setText("I meant: " + lastRecording.slice(0, 990));
                  setReview(true);
                }}>Clarify last recording</button>}
            </form>
          </div>}

          <div className="flex flex-wrap gap-2 border-t border-[#d9dfd4] pt-4">
            {!feedback && !stopUnconfirmed && session.state !== "ended" && (
              <button type="button" disabled={locked} onClick={() => void end()}>{safety ? "View feedback" : "End session"}</button>
            )}
            <button type="button" disabled={locked || stopUnconfirmed} onClick={() => void start(true)}>
              <RotateCcw aria-hidden="true" size={16} /> {safety || session.state === "ended" ? "Start a new session" : "Restart"}
            </button>
          </div>
        </section>}
      </div>
      {problem && !session && <p role="alert" className="technical-panel mt-4">{problem}</p>}
      {feedback && <section aria-labelledby="feedback" className="panel mt-5">
        <h2 id="feedback" ref={feedbackHeading} tabIndex={-1} className="display-title feedback-heading">Session feedback</h2>
        <p className="font-medium">{completionLabel[feedback.completion]}</p>
        <p className="rounded-xl bg-[#edf1e9] p-4">{feedback.reflection}</p>
        <p className="text-sm text-[#4d5b51]">{feedback.completed_turns} completed {feedback.completed_turns === 1 ? "turn" : "turns"}
          {feedback.outcome === "refusal_respected" && " · " + outcomeLabel.refusal_respected}</p>
        <p className="text-sm text-[#4d5b51]">{feedback.label}</p>
        <div className="grid gap-3 sm:grid-cols-3">
          {feedback.items.map(item => <article key={item.topic} className="feedback-card" data-assessment={item.assessment}>
            <h3 className="font-semibold capitalize">{item.topic}</h3>
            <p className="assessment-label">{assessmentLabel[item.assessment]}</p>
            {item.strength && <p className="mt-3 text-sm"><strong>What worked</strong><br />{item.strength}</p>}
            {item.evidence.map((evidence, index) => (
              <blockquote key={index} className="evidence-quote">
                Turn {evidence.turn} · “{evidence.quote}”
              </blockquote>
            ))}
            <p className="mt-3 text-sm"><strong>Try next</strong> · {item.improvement}</p>
            <p className="feedback-example"><strong>Example</strong><br />“{item.example}”</p>
          </article>)}
        </div>
      </section>}
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
