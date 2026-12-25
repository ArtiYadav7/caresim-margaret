import { useEffect, useRef, useState } from "react";
import { getSpeech, type Session, type VoiceSource } from "./api";

type VoiceReply = { turnId: string | null; text: string };

export function usePlayback(deviceVoiceSelected: boolean) {
  const [speaking, setSpeaking] = useState(false);
  const [hint, setHint] = useState("");
  const request = useRef<AbortController | null>(null);
  const activeKey = useRef<string | null>(null);
  const audio = useRef<HTMLAudioElement | null>(null);
  const utterance = useRef<SpeechSynthesisUtterance | null>(null);
  const urls = useRef(new Map<string, { url: string; source: VoiceSource }>());
  const requestedReplies = useRef(new Set<string>());

  function release() {
    activeKey.current = null;
    request.current?.abort();
    if (audio.current) {
      audio.current.onended = audio.current.onerror = null;
      audio.current.pause();
      audio.current = null;
    }
    if (utterance.current) {
      utterance.current.onend = utterance.current.onerror = null;
      window.speechSynthesis?.cancel();
      utterance.current = null;
    }
  }

  function stop() {
    release();
    setSpeaking(false);
  }

  function clearCache() {
    for (const clip of urls.current.values()) URL.revokeObjectURL(clip.url);
    urls.current.clear();
    requestedReplies.current.clear();
  }

  useEffect(() => {
    window.speechSynthesis?.getVoices();
    return () => {
      release();
      clearCache();
    };
  }, []);

  function speakOnDevice(text: string, label: string, active: AbortController, finish: () => void,
    unavailable: string, blocked: string, facilitator = false) {
    try {
      const synth = window.speechSynthesis;
      const voices = synth?.getVoices().filter(voice => voice.localService && /^en(?:[-_]|$)/i.test(voice.lang)) ?? [];
      const voice = (facilitator
        ? voices.find(voice => voice.default)
        : voices.find(voice => /susan|hazel|zira|aria|jenny/i.test(voice.name))) ?? voices[0];
      if (!synth || !voice || typeof SpeechSynthesisUtterance !== "function") {
        setHint(unavailable);
        finish();
        return;
      }
      const line = new SpeechSynthesisUtterance(text);
      line.voice = voice;
      line.lang = voice.lang;
      line.rate = facilitator ? 0.95 : 0.91;
      line.onend = finish;
      line.onerror = () => {
        if (!active.signal.aborted) setHint(blocked);
        finish();
      };
      utterance.current = line;
      setHint(label);
      synth.speak(line);
    } catch {
      setHint(blocked);
      finish();
    }
  }

  function playFacilitator(text: string) {
    stop();
    const active = new AbortController();
    request.current = active;
    setSpeaking(true);
    speakOnDevice(text, "Facilitator · device voice", active, () => {
      if (!active.signal.aborted) setSpeaking(false);
    }, "No local English voice is available. Read the safety message below.",
    "Safety audio could not play. Try replay or read the safety message below.", true);
  }

  async function play(session: Session, reply: VoiceReply) {
    const key = session.session_id + "/" + (reply.turnId ?? "opening");
    if (activeKey.current === key) return;
    stop();
    activeKey.current = key;
    setHint("");
    const active = new AbortController();
    request.current = active;
    setSpeaking(true);
    const finish = () => {
      if (!active.signal.aborted) {
        activeKey.current = null;
        setSpeaking(false);
      }
    };
    let localStarted = false;

    function playLocally() {
      if (active.signal.aborted || localStarted) return;
      localStarted = true;
      const label = deviceVoiceSelected ? "Browser voice · device"
        : session.simulation_mode === "groq" ? "Browser fallback · device voice" : "Mock mode · browser speech";
      speakOnDevice(reply.text, label, active, finish,
        "No local English voice is available. Read the transcript or try replay.",
        "Playback was blocked. Try replay or read the transcript.");
    }

    if (deviceVoiceSelected || session.simulation_mode === "mock" || (!urls.current.has(key) && requestedReplies.current.has(key))) {
      playLocally();
      return;
    }
    try {
      let clip = urls.current.get(key);
      if (!clip) {
        requestedReplies.current.add(key);
        const rendered = await getSpeech(session, reply.turnId, active.signal);
        if (active.signal.aborted) return;
        if (!rendered) {
          playLocally();
          return;
        }
        clip = { url: URL.createObjectURL(rendered.blob), source: rendered.source };
        urls.current.set(key, clip);
        if (urls.current.size > 6) {
          const oldest = urls.current.entries().next().value;
          if (oldest) {
            URL.revokeObjectURL(oldest[1].url);
            urls.current.delete(oldest[0]);
          }
        }
      }
      const player = new Audio(clip.url);
      player.playbackRate = 0.94;
      audio.current = player;
      player.onended = finish;
      player.onerror = playLocally;
      await player.play();
      if (!active.signal.aborted && !localStarted) {
        setHint(clip.source === "gemini" ? "Gemini voice" : "Groq Orpheus voice");
      }
    } catch {
      playLocally();
    }
  }

  function clear() {
    stop();
    clearCache();
    setHint("");
  }

  return { speaking, hint, play, playFacilitator, stop, clear };
}
