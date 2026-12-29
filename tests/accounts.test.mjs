import test from "node:test";
import assert from "node:assert/strict";
import {accountUser, portfolioKey, portfolioPaths, PortfolioVault} from "../ui/vault.mjs";

const phrase = "a fictional test phrase";
const label = "Döviz portfolio";
const sample = JSON.stringify({format: "portfolio-visualizer-offline", workspace: "statement", skipped: [5]});
const user = {uuid: "demo-id", username: "demo"};
const key = await portfolioKey(user.uuid, phrase);

function setup() {
  const files = new Map();
  const provider = {
    appID: "fictional",
    auth: {isSignedIn: () => true, getUser: async () => user},
    fs: {
      async readdir(path) {
        assert.equal(path, ".");
        return Array.from(files.keys(), name => ({name}));
      },
      async write(path, data, options) {
        assert.equal(options.overwrite, false);
        assert.equal(options.dedupeName, false);
        assert.equal(files.has(path), false);
        files.set(path, new Blob([data]));
      },
      async read(path) { return files.get(path); },
      async delete(path, options) {
        assert.equal(options.recursive, false);
        files.delete(path);
      }
    }
  };
  return {files, provider, vault: new PortfolioVault(provider, user.uuid, key, 1000)};
}

test("a second browser can reopen a saved copy with just the account and phrase", async () => {
  const {provider, files, vault} = setup();
  assert.equal(key.extractable, false);
  const path = await vault.save(label, "Brokerage statement", sample);
  assert.ok(!path.includes(label));
  assert.ok(!path.includes("/"));
  assert.ok(!(await files.get(path).text()).includes("statement"));
  const second = new PortfolioVault(provider, user.uuid, await portfolioKey(user.uuid, phrase), 1000);
  await second.refresh();
  assert.equal(second.items.length, 1);
  assert.equal(second.items[0].name, label);
  assert.equal(second.items[0].kind, "statement");
  assert.equal(await second.open(second.items[0].path), sample);
});

test("same-name saves are independent and only selected versions can be removed", async () => {
  const {files, vault} = setup();
  const a = await vault.save("Growth", "Transaction log", "log A");
  const b = await vault.save("Growth", "Transaction log", "log B");
  assert.equal(files.size, 2);
  assert.equal(vault.items[0].kind, "log");
  assert.notEqual(a, b);
  assert.equal(await vault.open(b), "log B");
  await vault.remove(a);
  await assert.rejects(vault.open(a), /Select/);
  await assert.rejects(vault.remove("../file"), /Select/);
  assert.deepEqual([...files.keys()], [b]);
});

test("the wrong passphrase and another identity cannot unlock or add to a populated library", async () => {
  const {provider, files, vault} = setup();
  await vault.save(label, "Brokerage statement", sample);
  for (const badKey of [await portfolioKey(user.uuid, phrase + "!"), await portfolioKey("different", phrase)]) {
    const other = new PortfolioVault(provider, user.uuid, badKey, 1000);
    await assert.rejects(other.refresh(), /unlock/);
    await assert.rejects(other.save("Test", "Transaction log", "later"), /unlock/);
    assert.equal(other.items.length, 0);
    assert.equal(files.size, 1);
  }
  await assert.rejects(portfolioKey(user.uuid, "short"), /12 characters/);
});

test("a changed account, signed-out session or temporary identity cannot access cloud operations", async () => {
  const {provider, vault, files} = setup();
  const a = await vault.save(label, "Brokerage statement", sample);
  provider.auth.getUser = async () => ({...user, uuid: "new-user"});
  await assert.rejects(vault.open(a), /same permanent/);
  await assert.rejects(vault.remove(a), /same permanent/);
  await assert.rejects(vault.save("new", "Brokerage statement", sample), /same permanent/);
  assert.equal(files.size, 1);
  provider.auth.getUser = async () => ({...user, is_temp: true});
  await assert.rejects(accountUser(provider), /permanent/);
  provider.auth.isSignedIn = () => false;
  await assert.rejects(vault.refresh(), /Sign in/);
});

test("mixed-up files, truncated copies and oversized projects are rejected", async () => {
  const {files, vault} = setup();
  const a = await vault.save("One", "Transaction log", "first");
  const b = await vault.save("Two", "Transaction log", "second");
  files.set(b, files.get(a));
  await assert.rejects(vault.open(b), /verify/);
  files.set(b, new Blob(["broken"]));
  await assert.rejects(vault.open(b), /size/);
  files.set(b, new Blob(["x".repeat(2000)]));
  await assert.rejects(vault.open(b), /size/);
  assert.equal(await vault.open(a), "first");
  await assert.rejects(vault.save("x", "Brokerage statement", "x".repeat(1001)), /size/);
  await assert.rejects(vault.save("  ", "Transaction log", sample), /short name/);
});

test("list ignores unrelated paths and reports unreadable entries without opening files", async () => {
  const {files, vault, provider} = setup();
  const a = await vault.save("Reference", "Brokerage statement", sample);
  files.set("other.json", new Blob());
  files.set("../" + a, new Blob());
  provider.fs.read = () => assert.fail("Listing should never fetch a portfolio");
  assert.deepEqual(await portfolioPaths(provider, user.uuid), [a]);
  files.set("pv1-" + "A".repeat(70) + ".pv", new Blob());
  await vault.refresh();
  assert.equal(vault.items.length, 1);
  assert.equal(vault.unreadable, 1);
});

test("a failed upload never reports success", async () => {
  const {vault, provider} = setup();
  provider.fs.write = async () => {};
  await assert.rejects(vault.save(label, "Brokerage statement", sample), /confirm the save/);
  assert.equal(vault.items.length, 0);
});
