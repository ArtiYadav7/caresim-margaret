const TARGET_RATE = 16_000;
const MAX_RECORDING_MS = 18_000;
const MIME_TYPES = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"];

export function canRecord() {
  return typeof navigator.mediaDevices?.getUserMedia === "function"
    && typeof window.MediaRecorder === "function" && typeof window.OfflineAudioContext === "function";
}

async function toWav(recording: Blob) {
  if (!recording.size) throw new Error("No audio was captured.");
  const decoder = new OfflineAudioContext(1, 1, TARGET_RATE);
  const audio = await decoder.decodeAudioData(await recording.arrayBuffer());
  if (!audio.length || audio.length > TARGET_RATE * 20) throw new Error("The recording is too long or empty.");

  const wav = new ArrayBuffer(44 + audio.length * 2);
  const view = new DataView(wav);
  const label = (offset: number, value: string) => {
    for (let index = 0; index < value.length; index++) view.setUint8(offset + index, value.charCodeAt(index));
  };
  label(0, "RIFF");
  view.setUint32(4, wav.byteLength - 8, true);
  label(8, "WAVE");
  label(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, TARGET_RATE, true);
  view.setUint32(28, TARGET_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  label(36, "data");
  view.setUint32(40, audio.length * 2, true);

  const channels = Array.from({ length: audio.numberOfChannels }, (_, index) => audio.getChannelData(index));
  for (let index = 0; index < audio.length; index++) {
    let sample = 0;
    for (const channel of channels) sample += channel[index];
    const mono = Math.max(-1, Math.min(1, sample / channels.length));
    view.setInt16(44 + index * 2, mono < 0 ? mono * 32768 : mono * 32767, true);
  }
  return new Blob([wav], { type: "audio/wav" });
}

export function microphoneError(error: unknown) {
  if (error instanceof DOMException && (error.name === "NotAllowedError" || error.name === "SecurityError")) {
    return "Microphone permission was denied. Allow it in browser settings or type your reply.";
  }
  if (error instanceof DOMException && error.name === "NotFoundError") {
    return "No microphone was found. Connect one or type your reply.";
  }
  return "The microphone could not be used. Check your device or type your reply.";
}

export interface Capture {
  send: () => void;
  cancel: () => void;
}

export async function record(
  signal: AbortSignal,
  onEncoding: () => void,
  onRecording: (file: Blob) => void,
  onError: (message: string) => void,
): Promise<Capture | null> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: { ideal: 1 } },
  });
  const release = () => stream.getTracks().forEach(track => track.stop());
  if (signal.aborted) {
    release();
    return null;
  }

  const chunks: Blob[] = [];
  const mimeType = MIME_TYPES.find(type => MediaRecorder.isTypeSupported(type));
  let recorder: MediaRecorder;
  try {
    recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    recorder.start();
  } catch (error) {
    release();
    throw error;
  }

  let sendRecording = false;
  let cancelled = false;
  const timeout = window.setTimeout(send, MAX_RECORDING_MS);
  const stop = () => {
    if (recorder.state !== "inactive") recorder.stop();
    release();
  };
  function send() {
    if (recorder.state === "inactive" || signal.aborted) return;
    sendRecording = true;
    onEncoding();
    stop();
  }
  function cancel() {
    cancelled = true;
    sendRecording = false;
    stop();
  }
  signal.addEventListener("abort", cancel, { once: true });
  recorder.ondataavailable = event => {
    if (event.data.size && !signal.aborted) chunks.push(event.data);
  };
  recorder.onerror = () => {
    cancel();
    if (!signal.aborted) onError("Recording stopped unexpectedly. Try again or type your reply.");
  };
  recorder.onstop = () => {
    window.clearTimeout(timeout);
    signal.removeEventListener("abort", cancel);
    release();
    if (cancelled || signal.aborted) return;
    if (!sendRecording) {
      onError("The microphone stopped unexpectedly. Try again or type your reply.");
      return;
    }
    void toWav(new Blob(chunks, { type: recorder.mimeType })).then(wav => {
      if (!signal.aborted) onRecording(wav);
    }).catch(() => {
      if (!signal.aborted) onError("This recording could not be read. Try again or type your reply.");
    });
  };
  return { send, cancel };
}
