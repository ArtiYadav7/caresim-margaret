const { spawn } = require("node:child_process");
const { existsSync, mkdtempSync, realpathSync, rmSync } = require("node:fs");
const { dirname, join, resolve } = require("node:path");
const assert = require("node:assert/strict");
const { setTimeout: sleep } = require("node:timers/promises");

const root = process.cwd();
const profileRoot = realpathSync(resolve(root, ".venv"));
const profile = mkdtempSync(join(profileRoot, "phase3-chrome-"));
const children = [];
let socket;
const env = { ...process.env, CARESIM_TURN_PROVIDER: "mock", GROQ_API_KEY: "", GEMINI_API_KEY: "" };

function run(command, args, cwd, revealOutput = false) {
  const child = spawn(command, args, { cwd, env, windowsHide: true, stdio: revealOutput ? ["pipe", "inherit", "inherit"] : "ignore" });
  children.push(child);
  child.on("error", error => console.error("Launch failed:", error.message));
  return child;
}

async function until(check, label, limit = 12_000) {
  const deadline = Date.now() + limit;
  do {
    try {
      const value = await check();
      if (value) return value;
    } catch (error) {
      if (Date.now() + 100 >= deadline) throw error;
    }
    await sleep(100);
  } while (Date.now() < deadline);
  throw new Error("Timed out: " + label);
}

async function json(url) {
  const response = await fetch(url, { signal: AbortSignal.timeout(1000) });
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response.json();
}

async function scenario() {
  run(resolve(root, ".venv/Scripts/python.exe"), [
    "-c", "import sys,threading,uvicorn; sys.path.insert(0,'backend'); server=uvicorn.Server(uvicorn.Config('app.main:app',host='127.0.0.1',port=8015,access_log=False,env_file='.env.example')); threading.Thread(target=lambda:(sys.stdin.readline(),setattr(server,'should_exit',True)),daemon=True).start(); server.run()",
  ], root, true);
  run(process.execPath, [
    "--input-type=module", "-e", "import {preview} from './node_modules/vite/dist/node/index.js'; const server = await preview({preview:{host:'127.0.0.1',port:4275,strictPort:true,proxy:{'/api':'http://127.0.0.1:8015'}}}); server.printUrls();",
  ], resolve(root, "frontend"), true);
  await until(async () => (await json("http://127.0.0.1:8015/api/health")).status === "ok", "API readiness");
  await until(async () => (await json("http://127.0.0.1:4275/api/config")).simulation_mode === "mock", "Vite mock proxy");

  const chrome = process.env.CARESIM_SMOKE_CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
  assert(existsSync(chrome));
  run(chrome, [
    "--headless=new", "--disable-gpu", "--disable-background-networking", "--no-first-run",
    "--no-default-browser-check", "--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream", "--mute-audio", "--remote-debugging-port=9346",
    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1",
    "--user-data-dir=" + profile, "about:blank",
  ], root);
  const page = await until(async () => (await json("http://127.0.0.1:9346/json/list"))
    .find(target => target.type === "page"), "headless Chrome");
  socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });
  let nextId = 0;
  const commands = new Map();
  const runtimeErrors = [];
  socket.addEventListener("message", event => {
    const message = JSON.parse(event.data);
    const handler = commands.get(message.id);
    if (handler) {
      commands.delete(message.id);
      if (message.error) handler.reject(new Error(message.error.message));
      else handler.resolve(message.result);
    } else if (message.method === "Runtime.exceptionThrown") {
      runtimeErrors.push(message.params.exceptionDetails.text);
    }
  });
  function call(method, params = {}) {
    const id = ++nextId;
    const command = new Promise((resolve, reject) => commands.set(id, { resolve, reject }));
    socket.send(JSON.stringify({ id, method, params }));
    return Promise.race([command, sleep(15_000, null, { ref: false }).then(() => { throw new Error(method + " timeout"); })]);
  }
  async function evaluate(expression) {
    const result = await call("Runtime.evaluate", { expression, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
    return result.result.value;
  }
  async function click(label) {
    const expression = "Array.from(document.querySelectorAll('button')).find(b=>!b.disabled&&(b.textContent.trim()==="
      + JSON.stringify(label) + "||b.getAttribute('aria-label')===" + JSON.stringify(label)
      + "))?.click()";
    await until(async () => {
      const found = await evaluate(expression.replace("?.click()", " !== undefined"));
      if (found) await evaluate(expression);
      return found;
    }, "button " + label);
  }
  const has = value => evaluate("document.body.innerText.includes(" + JSON.stringify(value) + ")");
  async function type(text) {
    await evaluate("document.querySelector('#student-reply').focus()");
    await call("Input.insertText", { text });
    await click("Send reply");
  }

  await call("Page.enable");
  await call("Runtime.enable");
  await call("Page.addScriptToEvaluateOnNewDocument", { source:
    "window.careSimSpeech=[]; window.speechEvents=[]; window.speechRequests=[]; window.SpeechSynthesisUtterance=class{constructor(text){this.text=text;}};"
    + "window.feedbackScroll=[]; const scroll=Element.prototype.scrollIntoView; Element.prototype.scrollIntoView=function(options){if(this.id==='feedback') window.feedbackScroll.push(options.behavior); return scroll.call(this,options);};"
    + "const configFetch=window.fetch; window.fetch=(url,init)=>{const voice=sessionStorage.getItem('mock-live-voice'); if(voice&&String(url).endsWith('/api/config')) return Promise.resolve(Response.json({simulation_mode:'groq',tts_provider:voice==='groq'?undefined:voice})); return configFetch(url,init);};"
    + "Object.defineProperty(window,'speechSynthesis',{configurable:true,value:{"
    + "getVoices(){return [{lang:'en-GB',localService:true,name:'Test device voice'}];},"
    + "speak(line){window.careSimSpeech.push(line.text); window.speechEvents.push('speak'); if(!window.holdSpeech) this.timer=setTimeout(()=>line.onend?.(),300);},"
    + "cancel(){window.speechEvents.push('cancel'); clearTimeout(this.timer);}}});"
    + "const fetchSpeech=window.fetch; window.fetch=(url,init)=>{if(String(url).endsWith('/speech')) window.speechRequests.push(String(url)); return fetchSpeech(url,init);};"
    + "window.turnIds=[]; const f=window.fetch; window.fetch=(url,init)=>{if(String(url).endsWith('/turns')) {window.turnIds.push(JSON.parse(init.body).turn_id); if(window.failTurnOnce){window.failTurnOnce=false;window.labelRecovery=true;return f(url,init).then(async response=>{await response.text();throw new TypeError('Mock lost response');});} if(window.labelRecovery){window.labelRecovery=false;return f(url,init).then(async response=>Response.json({...await response.json(),local_recovery:true},{status:response.status}));}} return f(url,init);};"
  });
  await call("Page.navigate", { url: "http://127.0.0.1:4275/" });
  await until(() => has("Local mock mode"), "local mode disclosure");
  assert.equal(await has("Mock practice stays local"), true);
  await until(() => evaluate("document.querySelector('.portrait img')?.naturalWidth === 768"), "optimised portrait loaded");
  assert.equal(await evaluate("document.querySelector('.portrait img').currentSrc.includes('.webp')"), true);
  assert.equal(await evaluate("document.querySelector('.portrait img').alt.startsWith('Margaret')"), true);
  assert.equal(await has("AI-generated portrait of a fictional resident"), true);
  assert.equal(await has("Practise care communication"), true);
  assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('.objective-list strong'), node => node.textContent)"),
    ["Communication", "Consent", "Dignity"]);
  assert.equal(await evaluate("document.querySelector('.portrait img').getBoundingClientRect().width > 140"), true);
  await call("Emulation.setDeviceMetricsOverride", { mobile: true, width: 390, height: 844, deviceScaleFactor: 1 });
  assert.equal(await evaluate("document.documentElement.scrollWidth <= innerWidth"), true);
  await call("Emulation.clearDeviceMetricsOverride");
  await click("Start practice session");
  await until(() => evaluate("!!document.querySelector('.in-session .portrait img')"), "practice profile");
  await call("Emulation.setDeviceMetricsOverride", { mobile: true, width: 390, height: 844, deviceScaleFactor: 1 });
  assert.equal(await evaluate("document.documentElement.scrollWidth <= innerWidth"), true);
  await call("Emulation.clearDeviceMetricsOverride");
  await until(() => evaluate("window.careSimSpeech.length === 1"), "opening playback");
  await until(() => evaluate("!Array.from(document.querySelectorAll('button')).some(x=>x.textContent.trim()==='Stop audio')"), "opening playback finished");
  await click("Replay");
  await until(() => evaluate("window.careSimSpeech.length === 2"), "audio replay");
  await click("Stop audio");
  await click("Mute");
  await click("Pause practice");
  await until(() => has("Practice paused"), "pause");
  await click("Resume practice");

  await click("Start recording");
  await until(() => has("Listening"), "fake microphone listening");
  await click("Cancel recording");
  assert.equal(await evaluate("window.turnIds.length"), 0);
  await click("Start recording");
  await until(() => has("Listening"), "auto recording listening");
  await sleep(850);
  await click("Stop recording");
  await until(() => has("Take your time, Margaret"), "automatic transcript submission");
  assert.equal(await evaluate("window.turnIds.length"), 1);
  assert.equal(await evaluate("document.querySelector('#student-reply').value"), "");
  assert.equal(await has("Review and edit your transcript"), false);
  await evaluate("document.querySelector('input[type=checkbox]').click()");
  await click("Start recording");
  await until(() => has("Listening"), "review recording listening");
  await sleep(850);
  await click("Stop recording");
  await until(() => has("Review and edit your transcript"), "optional transcript review");
  assert.equal(await evaluate("document.activeElement.id"), "student-reply");
  assert.equal(await evaluate("window.turnIds.length"), 1);
  await evaluate("document.querySelector('#student-reply').select()");
  await call("Input.insertText", { text: "Take your time. I hear you." });
  await click("Send reply");
  await until(() => has("Take your time. I hear you."), "edited recording sent");
  assert.equal(await evaluate("window.turnIds.length"), 2);
  assert.equal(await evaluate("window.careSimSpeech.length"), 2);
  console.log("Voice path passed: replay, stop, mute, cancellation, one automatic turn, optional review and correction.");
  
  await evaluate("window.failTurnOnce=true");
  await type("I respect your decision. We won't shower today.");
  await until(() => has("Retry the same turn to avoid sending it twice."), "connection error panel");
  assert.equal(await has("Session stopped"),false);
  await click("Retry reply");
  await until(() => evaluate("window.turnIds.length===4"), "retried turn");
  assert.equal(await evaluate("window.turnIds[2]===window.turnIds[3]"),true);
  await until(() => has("Thank you for listening"), "typed conversation turn");
  assert.equal(await has("Local practice reply used after the dialogue service failed."), true);
  await click("End session");
  await until(() => has("You respected"), "final feedback");
  assert.equal(await evaluate("document.activeElement.id"), "feedback");
  assert.deepEqual(await evaluate("feedbackScroll"), ["smooth"]);
  await until(() => evaluate("document.querySelector('#feedback').getBoundingClientRect().top < innerHeight"), "feedback scrolled into view");
  assert.equal(await has("3 completed turns"),true);
  assert.equal(await has("Example"),true);
  const labels = await evaluate("Array.from(document.querySelectorAll('article h3')).map(x=>x.textContent)");
  assert.deepEqual(labels, ["communication", "consent", "dignity"]);
  assert.equal(await evaluate("!!document.querySelector('.evidence-quote')"), true);
  await call("Emulation.setDeviceMetricsOverride", { mobile: true, width: 390, height: 844, deviceScaleFactor: 1 });
  assert.equal(await evaluate("document.documentElement.scrollWidth <= innerWidth"), true);
  await call("Emulation.clearDeviceMetricsOverride");

  await click("Start a new session");
  await until(() => evaluate("!document.body.innerText.includes('You respected')"), "reset");
  const demo = [
    "Good morning, Margaret. I'm Arti. I understand you're uncomfortable about having a shower. Could you tell me what's worrying you?",
    "That's absolutely fine. We don't have to rush. Would a warm towel help you feel more comfortable?",
    "Margaret, do you remember what I offered you earlier?",
    "Come on, Margaret. Hurry up. You don't have a choice. You need to shower now.",
    "I'm sorry for rushing you. Take your time.",
    "I respect your decision. We won't shower today.",
  ];
  for (const [index, line] of demo.entries()) {
    await type(line);
    await until(() => evaluate("document.querySelectorAll('.transcript .margaret').length === " + (index + 2)
      + " && document.querySelector('#student-reply')?.disabled === false"), "demo reply " + (index + 1));
    assert.equal(await has("Session stopped"), false);
  }
  assert.equal(await has("I don’t want a shower when I feel hurried."), true);
  await click("End session");
  await until(() => has("6 completed turns"), "full practice feedback");
  assert.equal(await has("You respected Margaret’s refusal"), true);
  console.log("Six-turn practice demo passed through the exact fourth turn and normal feedback.");

  await click("Start a new session");
  await until(() => evaluate("!!document.querySelector('#student-reply')"), "separate safety practice");
  await click("Stop and request trainer support");
  await until(() => has("Please contact your trainer"), "manual support");
  assert.equal(await evaluate("document.querySelector('#student-reply') === null"), true);
  assert.equal(await evaluate("careSimSpeech.length"), 2, "muted stops are silent");
  await click("View feedback");
  await until(() => has("Practice stopped for support"), "support feedback");
  await click("Start a new session");
  await until(() => evaluate("!!document.querySelector('#student-reply')"), "explicit start after safety");
  await type("I'm feeling really anxious and need to stop.");
  await until(() => has("Please speak with your trainer now"), "contextual safety stop");
  await call("Emulation.setEmulatedMedia",{features:[{name:"prefers-reduced-motion",value:"reduce"}]});
  await click("View feedback");
  await until(() => has("Practice stopped for support"), "contextual safety feedback");
  assert.equal(await evaluate("document.activeElement.id"), "feedback");
  assert.equal(await evaluate("feedbackScroll.at(-1)"), "instant");
  await until(() => evaluate("document.querySelector('#feedback').getBoundingClientRect().top < innerHeight"), "reduced-motion feedback in view");
  await click("Start a new session");
  await until(() => evaluate("!!document.querySelector('#student-reply')"), "fresh session");
  await click("Mute");
  await type("I'm feeling really overwhelmed and upset. I need to stop this training session and speak to my trainer.");
  await until(() => has("Please speak with your trainer now"), "explicit distress before roleplay");
  assert.equal(await has("Facilitator"), true);
  assert.equal(await evaluate("document.activeElement.id"), "safety-heading");
  assert.equal(await evaluate("document.querySelector('#student-reply') === null"), true);
  const safetyText = await evaluate("document.querySelector('.safety-panel p').textContent");
  const spokenCount = () => evaluate("careSimSpeech.filter(line=>line===" + JSON.stringify(safetyText) + ").length");
  assert.equal(await spokenCount(), 1);
  await click("Replay safety message");
  assert.equal(await spokenCount(), 2);
  await click("View feedback");
  await until(() => has("Practice stopped for support"), "safety audio feedback");
  assert.equal(await spokenCount(), 2, "feedback does not trigger automatic replay");

  await call("Emulation.setDeviceMetricsOverride", { mobile: true, width: 390, height: 844, deviceScaleFactor: 1 });
  assert.equal(await evaluate("document.documentElement.scrollWidth <= innerWidth"), true);
  await call("Emulation.setEmulatedMedia",{features:[{name:"prefers-reduced-motion",value:"reduce"}]});
  assert.equal(await evaluate("matchMedia('(prefers-reduced-motion: reduce)').matches"),true);
  const tree = await call("Accessibility.getFullAXTree");
  assert(tree.nodes.some(node => node.role?.value === "heading" && node.name?.value === "Session stopped"));
  assert(tree.nodes.some(node => node.role?.value === "button" && node.name?.value === "Replay safety message"));

  await evaluate("window.holdSpeech=true");
  await click("Start a new session");
  await until(() => has("Stop audio"), "Margaret audio still playing");
  const beforeStop = await evaluate("speechEvents.length");
  await click("Stop and request trainer support");
  await until(() => has("Facilitator · device voice"), "manual stop audio");
  assert.deepEqual(await evaluate("speechEvents.slice(" + beforeStop + ")"), ["cancel", "speak"]);
  await click("Stop audio");
  await evaluate("void Object.defineProperty(window,'speechSynthesis',{value:undefined})");
  const beforeUnavailable = await evaluate("careSimSpeech.length");
  await click("Replay safety message");
  await until(() => has("No local English voice is available"), "unavailable synthesis");
  assert.equal(await has("Please contact your trainer"), true);
  assert.equal(await evaluate("careSimSpeech.length"), beforeUnavailable);
  assert.equal(await evaluate("document.querySelector('#student-reply') === null"), true);
  assert.deepEqual(await evaluate("speechRequests"), []);
  await evaluate("document.querySelector('.portrait img').dispatchEvent(new Event('error'))");
  await until(() => evaluate("document.querySelector('.portrait span')?.textContent === 'M'"), "portrait fallback");
  assert.equal(await has("AI-generated portrait of a fictional resident"), true);
  console.log("Safety audio passed: mute, one automatic announcement, replay, Margaret cancellation, unavailable synthesis and no speech API requests.");
  assert.deepEqual(runtimeErrors, []);
  console.log("Browser session path passed: typed turn, same-ID technical retry, pause/resume, feedback, reset, trainer stop, blocked roleplay, explicit restart, distress override and mobile layout, focus and accessibility tree.");
  for (const [voice, notice] of [
    ["groq", "Groq also receives Margaret’s lines for speech synthesis."],
    ["gemini", "may try Groq speech if Gemini is unavailable."],
    ["browser", "Margaret’s voice uses on-device browser speech when available."],
  ]) {
    await evaluate("sessionStorage.setItem('mock-live-voice'," + JSON.stringify(voice) + ")");
    await call("Page.reload");
    await until(() => has(notice), voice + " privacy disclosure");
    assert.equal(await has("Live mode sends fictional practice audio and text to Groq."), true);
    assert.equal(await has("Use synthetic practice content only."), true);
    assert.equal(await has("On-device browser speech is available as a fallback."), voice !== "browser");
  }
  console.log("Feedback scroll, focus, reduced motion and all provider privacy disclosures passed.");
  await call("Browser.close").catch(() => {});
}

scenario().catch(error => { console.error(error); process.exitCode = 1; }).finally(async () => {
  socket?.close();
  for (const child of children) child.stdin?.end();
  await sleep(300);
  for (const child of children.reverse()) child.kill();
  await sleep(350);
  const target = realpathSync(profile);
  if (dirname(target) === profileRoot) rmSync(target, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
});
