// A short, quiet tactile click synthesized locally. No audio resources on page load.
export default function render({parentElement}) {
  const button = parentElement.querySelector("button");
  const preference = "portfolio.interfaceSounds";
  let audio, enabled = false, disposed = false;
  try { enabled = sessionStorage.getItem(preference) === "on"; } catch { /* storage is optional */ }

  function paint() {
    button.setAttribute("aria-pressed", String(enabled));
    button.querySelector("span").textContent = enabled ? "Sound on" : "Sound off";
    button.title = enabled ? "Mute interface sounds" : "Turn on soft clicks for actions and replay";
  }
  function set(value) {
    enabled = value;
    try {
      if (value) sessionStorage.setItem(preference, "on");
      else sessionStorage.removeItem(preference);
    } catch { /* keep working when storage is blocked */ }
    paint();
  }
  function close() {
    if (audio && audio.state !== "closed") audio.close().catch(() => {});
    audio = undefined;
  }
  async function clickSound() {
    if (!enabled || disposed) return;
    try {
      const Context = window.AudioContext || window.webkitAudioContext;
      const ctx = audio ??= new Context();
      if (ctx.state !== "running") await ctx.resume();
      if (disposed || !enabled || audio !== ctx) return;
      const now = ctx.currentTime;
      const tap = ctx.createOscillator();
      const level = ctx.createGain();
      tap.frequency.setValueAtTime(920, now);
      tap.frequency.exponentialRampToValueAtTime(360, now + .04);
      level.gain.setValueAtTime(0, now);
      level.gain.linearRampToValueAtTime(.045, now + .003);
      level.gain.exponentialRampToValueAtTime(.0001, now + .055);
      tap.connect(level).connect(ctx.destination);
      tap.start(now);
      tap.stop(now + .06);
    } catch {
      if (disposed || !enabled) return;
      set(false);
      close();
      parentElement.querySelector("small").textContent = "Audio unavailable";
    }
  }
  function feedback(event) {
    if (!enabled || !event.isTrusted) return;
    // Streamlit controls and the replay live in different shadow roots.
    // Listen only to explicit actions, never typing, chart playback or scrubbing.
    const path = event.composedPath();
    if (path.includes(button)) return;
    const action = path.some(el => el.matches?.(
      ".stButton button:enabled, .stFormSubmitButton button:enabled, " +
      ".st-key-workspace input[type=radio], .st-key-statement_source input[type=radio], " +
      "#replay button:enabled, #plot .marker"
    ));
    if (action) clickSound();
  }
  paint();
  button.onclick = () => {
    parentElement.querySelector("small").textContent = "";
    set(!enabled);
    if (enabled) clickSound();
    else close();
  };
  document.addEventListener("click", feedback, true);
  return () => {
    disposed = true;
    document.removeEventListener("click", feedback, true);
    button.onclick = null;
    close();
  };
}
