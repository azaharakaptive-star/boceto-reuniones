// Pasa audio a texto dentro del propio dispositivo (Whisper con transformers.js).
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js";

let asr = null, current = "";
const files = {};

async function load(model) {
  if (asr && current === model) return;
  asr = null;
  const cb = p => {
    if (p.status === "progress" && p.file) {
      files[p.file] = { l: p.loaded || 0, t: p.total || 0 };
      let l = 0, t = 0;
      for (const f of Object.values(files)) { l += f.l; t += f.t; }
      postMessage({ type: "progress", loaded: l, total: t });
    }
  };
  asr = await pipeline("automatic-speech-recognition", model, { dtype: "q8", device: "wasm", progress_callback: cb });
  current = model;
}

const junk = /amara\.org|subt[ií]tulos|gracias por ver|suscr[ií]bete|^\s*[\.\s…¡!¿?]*\s*$/i;

self.onmessage = async e => {
  const { model, audio, cuts } = e.data;
  try {
    await load(model);
    postMessage({ type: "ready" });
    for (let i = 0; i < cuts.length; i++) {
      const [s, en] = cuts[i];
      const seg = audio.subarray(s, en);
      let sum = 0;
      for (let j = 0; j < seg.length; j += 16) sum += seg[j] * seg[j];
      const rms = Math.sqrt(sum / Math.max(1, seg.length / 16));
      let text = "";
      if (rms > 0.003) {
        const r = await asr(seg, { language: "spanish", task: "transcribe" });
        text = String(r.text || "").trim();
        if (text.length < 60 && junk.test(text)) text = "";
      }
      postMessage({ type: "chunk", i, n: cuts.length, start: s / 16000, text });
    }
    postMessage({ type: "done" });
  } catch (err) {
    postMessage({ type: "error", message: String(err && err.message || err) });
  }
};
