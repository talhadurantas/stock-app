// Component reruns replace the DOM. Keep only an in-memory session for this tab.
// The account, passphrase and key never become Streamlit widget values.
let activeLibrary;

export default function render({parentElement, data, setTriggerValue}) {
  if (activeLibrary?.session !== data.session) {
    activeLibrary = {session: data.session, expanded: false, message: "", name: "", selected: ""};
  }
  const state = activeLibrary;
  const el = id => parentElement.querySelector("#" + id);
  const text = (id, value) => { el(id).textContent = value; };
  const visible = (id, value) => { el(id).hidden = !value; };
  const send = (action, details = {}) => setTriggerValue("event", {session: data.session, action, ...details});
  const clearInputs = () => { el("phrase").value = el("again").value = ""; };

  function message(value = "", error = false) {
    state.message = value;
    state.error = error;
    state.paint();
  }

  function paint() {
    const {provider, user, vault, expanded, ask, empty} = state;
    el("toggle").setAttribute("aria-expanded", String(expanded));
    visible("panel", expanded);
    visible("guest", !user && !ask);
    visible("signed", user && !ask);
    visible("confirm", ask);
    visible("unlock", user && !vault && empty !== undefined);
    visible("copies", vault);
    text("summary", user ? user.name + (vault ? " · " + vault.items.length + " saved" : " · Locked") : "Guest · Sign in");
    text("user", user ? "Signed in as " + user.name : "");
    text("login", provider ? "Sign in with Puter" : state.busy ? "Preparing sign-in…" : "Retry connection");
    visible("repeat", empty);
    el("again").required = !!empty;
    el("phrase").autocomplete = empty ? "new-password" : "current-password";
    text("unlockButton", empty ? "Set passphrase" : "Unlock portfolios");
    text("explain", empty
      ? "Choose a separate passphrase of at least 12 characters. Keep it safe. It can’t be recovered. You’ll need it on other devices after your first save."
      : "Use your portfolio passphrase to unlock saved copies in this tab. It can’t be reset by Puter.");
    if (vault) {
      text("source", data.fingerprint ? "Save this " + data.workspace.toLowerCase() : "Save a portfolio");
      text("hint", data.notice || "Includes prices and what-if choices. Each save creates a separate encrypted copy.");
      visible("save", data.fingerprint);
      el("name").value = state.name;
      const count = vault.items.length;
      text("count", "Saved copies · " + count);
      visible("empty", !count);
      visible("list", count);
      text("missing", vault.unreadable ? vault.unreadable + " other copies couldn’t be unlocked." : "");
      const choices = el("choice");
      choices.replaceChildren(...vault.items.map(item => {
        const date = new Date(item.time).toLocaleString(undefined, {dateStyle: "medium", timeStyle: "medium"});
        const kind = item.kind === "log" ? "Log" : "Statement";
        return new Option(item.name + " · " + kind + " · " + date, item.path);
      }));
      if (vault.items.some(t => t.path === state.selected)) choices.value = state.selected;
      state.selected = choices.value;
    } else {
      el("choice").replaceChildren();
      el("name").value = "";
      text("count", "Saved copies");
      text("missing", "");
      text("source", "");
      text("hint", "");
    }
    text("question", ask?.question || "");
    text("yes", ask?.action || "");
    text("status", state.message);
    el("status").classList.toggle("error", !!state.error);
    for (const input of parentElement.querySelectorAll("#panel button, input, select")) {
      input.disabled = !!state.busy || !!state.pending;
    }
  }
  state.paint = paint;

  async function run(label, work) {
    if (state.busy || state.pending) return;
    state.busy = true;
    message(label);
    try {
      const result = await work();
      if (activeLibrary === state) message(result);
    } catch (error) {
      const detail = error instanceof LibraryError ? error.message :
        error?.error === "popup_blocked" ? "Allow pop-ups for this site, then sign in again." :
        error?.error === "auth_window_closed" ? "Sign-in cancelled. You can keep working as a guest." :
        "Couldn’t reach your Puter storage. Check the connection and try again. Offline files still work.";
      message(detail, true);
    } finally {
      state.busy = false;
      state.paint();
    }
  }

  async function identify() {
    try {
      state.user = await accountUser(state.provider);
    } catch (error) {
      state.provider.auth.signOut();
      throw error;
    }
    await refresh();
  }
  function connect() {
    return run("Preparing sign-in…", async () => {
      state.provider = await loadProvider();
      if (state.provider.auth.isSignedIn()) await identify();
    });
  }

  async function refresh() {
    if (state.vault) await state.vault.refresh();
    else state.empty = (await portfolioPaths(state.provider, state.user.id)).length === 0;
  }

  function confirm(question, action, execute) {
    state.ask = {question, action, execute};
    message();
    el("cancel").focus();
  }

  el("toggle").onclick = () => {
    state.expanded = !state.expanded;
    if (!state.expanded) {
      clearInputs();
      state.ask = null;
    }
    paint();
    if (state.expanded && !state.provider) connect();
  };
  el("login").onclick = () => {
    if (!state.provider) return connect();
    return run("Complete sign-in in the Puter window.", async () => {
      await state.provider.auth.signIn({attempt_temp_user_creation: false, request_auth: true});
      await identify();
    });
  };
  el("refresh").onclick = () => run("Checking saved copies…", refresh);
  el("unlock").onsubmit = event => {
    event.preventDefault();
    const phrase = el("phrase").value;
    const matches = !state.empty || el("again").value === phrase;
    clearInputs();
    if (!matches) return message("The passphrases don’t match. Try again.", true);
    return run("Unlocking your library…", async () => {
      const key = await portfolioKey(state.user.id, phrase);
      const vault = new PortfolioVault(state.provider, state.user.id, key, data.limit);
      await vault.refresh();
      state.vault = vault;
      return vault.items.length ? "Your portfolios are unlocked." : "Ready for your first save in this tab.";
    });
  };

  el("name").oninput = () => { state.name = el("name").value; };
  el("choice").onchange = () => { state.selected = el("choice").value; message(); };
  el("save").onsubmit = event => {
    event.preventDefault();
    if (state.pending || state.busy || !state.vault || !data.fingerprint) return;
    if (!state.name.trim()) return message("Enter a portfolio name.", true);
    state.pending = data.fingerprint;
    message("Preparing a copy of this replay…");
    send("save", {fingerprint: data.fingerprint});
  };

  el("cancel").onclick = () => { state.ask = null; message(); };
  el("yes").onclick = () => {
    const {execute} = state.ask;
    state.ask = null;
    execute();
  };
  el("open").onclick = () => {
    const item = state.vault.items.find(t => t.path === state.selected);
    confirm("Open “" + item.name + "”? Your browser sends the decrypted project to Streamlit for analysis in memory. This replaces your " +
      (item.kind === "log" ? "transaction log." : "brokerage statement."), "Open portfolio", () =>
      run("Verifying saved copy…", async () => {
        const snapshot = await state.vault.open(item.path);
        if (state !== activeLibrary) return;
        state.name = item.name;
        send("open", {snapshot});
        return "Opening portfolio…";
      }));
  };
  el("remove").onclick = () => {
    const item = state.vault.items.find(t => t.path === state.selected);
    confirm("Delete “" + item.name + "” from " + new Date(item.time).toLocaleString() +
      " on every device? This copy can’t be restored in the app.", "Delete this copy", () =>
      run("Removing saved copy…", async () => {
        await state.vault.remove(item.path);
        return "Saved copy deleted.";
      }));
  };
  el("logout").onclick = () => confirm("Sign out and clear both workspaces in this tab? Unsaved changes will be lost.",
    "Sign out and clear", () => {
      state.provider.auth.signOut();
      Object.assign(state, {expanded: false, vault: null, user: null, name: "", selected: ""});
      message();
      activeLibrary = undefined;
      clearInputs();
      send("signout");
    });

  if (data.result === "opened") {
    state.expanded = false;
    state.message = "Opened from your saved copies.";
  } else if (data.result === "invalid") {
    state.message = "This project is invalid. Your workspace is unchanged.";
    state.error = true;
  }
  if (state.pending) {
    const expected = state.pending;
    state.pending = null;
    if (expected !== data.fingerprint || !data.snapshot) {
      message("The replay changed. Review the current inputs before saving again.", true);
    } else {
      run("Encrypting and saving…", async () => {
        state.selected = await state.vault.save(state.name, data.workspace, data.snapshot);
        return "Encrypted copy saved. Sign in with the same account and passphrase on another device.";
      });
    }
  }
  paint();
}
