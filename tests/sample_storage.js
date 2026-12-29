// Only the offline browser fixture includes this adapter. It stores opaque
// blobs in this test origin so another tab can stand in for a second device.
function loadProvider() {
  let signedIn = false;
  const prefix = "test-portfolio/";
  return Promise.resolve({
    appID: "mock-storage",
    auth: {
      async signIn() { signedIn = true; },
      isSignedIn() { return signedIn; },
      async getUser() { return {username: "Demo investor", uuid: "fictional-investor"}; },
      signOut() { signedIn = false; }
    },
    fs: {
      async readdir() {
        return Object.keys(localStorage).filter(k => k.startsWith(prefix)).map(k => ({name: k.slice(prefix.length)}));
      },
      async read(path) {
        const bytes = Uint8Array.from(atob(localStorage.getItem(prefix + path)), c => c.charCodeAt(0));
        return new Blob([bytes]);
      },
      async write(path, bytes, options) {
        if (options.overwrite !== false || localStorage.getItem(prefix + path)) throw new Error("Conflict");
        let text = "";
        for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode(...bytes.subarray(i, i + 8192));
        localStorage.setItem(prefix + path, btoa(text));
      },
      async delete(path) { localStorage.removeItem(prefix + path); }
    }
  });
}
