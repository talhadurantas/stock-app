// Load the pinned browser build only when the user opens My portfolios.
// The CDN serves .cjs as application/node. Check the exact bytes before
// giving the browser a local script URL with a JavaScript media type.
let loadingPuter;
async function startPuter() {
  if (!window.isSecureContext || !window.crypto?.subtle || !("integrity" in Request.prototype)) {
    throw new LibraryError("Open this app over HTTPS in an up-to-date browser to sign in.");
  }
  // This is a website, never a Puter-hosted app. No launch parameters.
  if ([...new URLSearchParams(location.search).keys()].some(k => k.startsWith("puter.") || k === "auth_token")) {
    throw new LibraryError("Open the app without sign-in parameters and try again.");
  }
  const url = "https://cdn.jsdelivr.net/npm/@heyputer/puter.js@2.6.5/dist/puter.cjs";
  const response = await fetch(url, {
    integrity: "sha384-cxUuIyzn+eZySBzLjYzu2EPLDC3wj9mbKTQdeLvXjlhkpHME6nS7DzYsio5hj6U0",
    credentials: "omit", referrerPolicy: "no-referrer", redirect: "error", signal: AbortSignal.timeout(20000)
  });
  if (!response.ok) throw new Error("Library unavailable");
  const src = URL.createObjectURL(new Blob([await response.arrayBuffer()], {type: "text/javascript"}));
  const script = document.createElement("script");
  try {
    await new Promise((resolve, reject) => {
      script.onload = resolve;
      script.onerror = reject;
      script.src = src;
      document.head.append(script);
    });
  } finally {
    script.remove();
    URL.revokeObjectURL(src);
  }
  const provider = window.puter;
  if (provider?.env !== "web" || provider.defaultGUIOrigin !== "https://puter.com" ||
      provider.APIOrigin !== "https://api.puter.com" || !provider.auth || !provider.fs) {
    throw new LibraryError("Sign-in couldn’t start. Reopen the app in a new browser tab.");
  }
  return provider;
}

function loadProvider() {
  loadingPuter ??= startPuter().catch(error => {
    loadingPuter = undefined;
    throw error;
  });
  return loadingPuter;
}
