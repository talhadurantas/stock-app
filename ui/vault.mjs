// Puter controls access to the app directory. Bind the encrypted inventory to the
// provider identity as well. Only the active browser tab holds the derived key.
const utf8 = new TextEncoder();
const decode = new TextDecoder("utf-8", {fatal: true});
const filePattern = /^pv1-([A-Za-z0-9_-]{45,240})\.pv$/;
const tagBytes = 16, ivBytes = 12;

export class LibraryError extends Error {}

export async function accountUser(provider, expected) {
  const user = provider.auth.isSignedIn() && await provider.auth.getUser();
  if (!user || user.is_temp || !user.uuid || !user.username || !provider.appID ||
      (expected && user.uuid !== expected)) {
    throw new LibraryError("Sign in again with the same permanent Puter account.");
  }
  return {id: user.uuid, name: user.username};
}

export async function portfolioKey(userId, phrase) {
  if (phrase.trim().length < 12) throw new LibraryError("Use at least 12 characters for the passphrase.");
  const material = await crypto.subtle.importKey("raw", utf8.encode(phrase), "PBKDF2", false, ["deriveKey"]);
  // The provider assigns a unique UUID to each account. Include the app and
  // format version so the same passphrase derives a distinct key per account.
  const salt = utf8.encode("portfolio-visualizer/v1/" + userId);
  return crypto.subtle.deriveKey({name: "PBKDF2", salt, iterations: 600000, hash: "SHA-256"},
    material, {name: "AES-GCM", length: 256}, false, ["encrypt", "decrypt"]);
}

async function seal(key, context, bytes) {
  const iv = crypto.getRandomValues(new Uint8Array(ivBytes));
  const cipher = await crypto.subtle.encrypt({name: "AES-GCM", iv, additionalData: utf8.encode(context)}, key, bytes);
  const result = new Uint8Array(iv.length + cipher.byteLength);
  result.set(iv);
  result.set(new Uint8Array(cipher), iv.length);
  return result;
}

async function unseal(key, context, bytes) {
  const iv = bytes.subarray(0, ivBytes);
  const plain = await crypto.subtle.decrypt({name: "AES-GCM", iv, additionalData: utf8.encode(context)},
    key, bytes.subarray(ivBytes));
  return decode.decode(plain);
}

// Each save has a fresh, authenticated filename. Decrypting only these short
// labels makes it possible to list versions without fetching financial records.
async function labelPath(key, name, workspace) {
  if (!name || utf8.encode(name).length > 72 || /[\u0000-\u001f]/.test(name)) {
    throw new LibraryError("Choose a short name of up to 72 bytes.");
  }
  const label = [Date.now(), workspace === "Transaction log" ? "log" : "statement", name];
  const encrypted = await seal(key, "portfolio-label/v1", utf8.encode(JSON.stringify(label)));
  const text = btoa(String.fromCharCode(...encrypted)).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
  if (text.length > 240) throw new LibraryError("Choose a shorter name.");
  return "pv1-" + text + ".pv";
}

async function describe(key, path) {
  const code = filePattern.exec(path)[1].replaceAll("-", "+").replaceAll("_", "/");
  const bytes = Uint8Array.from(atob(code), c => c.charCodeAt(0));
  const [time, kind, name] = JSON.parse(await unseal(key, "portfolio-label/v1", bytes));
  if (!Number.isSafeInteger(time) || !["log", "statement"].includes(kind) || typeof name !== "string") {
    throw new LibraryError("Invalid portfolio label.");
  }
  return {path, time, kind, name};
}

export async function portfolioPaths(provider, userId) {
  await accountUser(provider, userId);
  const files = await provider.fs.readdir(".");
  return files.filter(f => !f.is_dir && typeof f.name === "string" && filePattern.test(f.name)).map(f => f.name);
}

export class PortfolioVault {
  constructor(provider, userId, key, limit) {
    this.provider = provider;
    this.userId = userId;
    this.key = key;
    this.limit = limit;
    this.items = [];
  }

  async refresh() {
    const paths = await portfolioPaths(this.provider, this.userId);
    const labels = await Promise.allSettled(paths.map(path => describe(this.key, path)));
    const items = labels.filter(t => t.status === "fulfilled").map(t => t.value);
    if (paths.length && !items.length) {
      throw new LibraryError("Couldn’t unlock your portfolios. Check the passphrase and try again.");
    }
    this.unreadable = paths.length - items.length;
    this.items = items.sort((a, b) => b.time - a.time);
  }

  async check(path) {
    if (!this.items.some(item => item.path === path)) throw new LibraryError("Select a saved copy first.");
    await accountUser(this.provider, this.userId);
  }

  async save(name, workspace, snapshot) {
    const body = utf8.encode(snapshot);
    if (!body.length || body.length > this.limit) throw new LibraryError("Check the project size and retry.");
    const path = await labelPath(this.key, name.trim(), workspace);
    const encrypted = await seal(this.key, path, body);
    await this.refresh(); // Another device may have made the first save in the meantime.
    await this.provider.fs.write(path, encrypted, {overwrite: false, dedupeName: false});
    await this.refresh();
    if (!this.items.some(t => t.path === path)) throw new LibraryError("Couldn’t confirm the save. Refresh the list.");
    return path;
  }

  async open(path) {
    await this.check(path);
    const file = await this.provider.fs.read(path);
    if (file.size > this.limit + tagBytes + ivBytes || file.size <= tagBytes + ivBytes) {
      throw new LibraryError("Unexpected file size. Your current workspace is unchanged.");
    }
    const bytes = new Uint8Array(await file.arrayBuffer());
    try {
      return await unseal(this.key, path, bytes);
    } catch {
      throw new LibraryError("Couldn’t verify this copy. Your current workspace is unchanged.");
    }
  }

  async remove(path) {
    await this.check(path);
    await this.provider.fs.delete(path, {recursive: false});
    await this.refresh();
    if (this.items.some(t => t.path === path)) throw new LibraryError("Couldn’t confirm removal. Refresh the list.");
  }
}
