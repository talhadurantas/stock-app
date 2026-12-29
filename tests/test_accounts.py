"""Check the one-shot browser bridge independently of Puter and the user's accounts."""

from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from accounts import KEY, handle_event, snapshot_data
from offline import open_project, save_statement_snapshot
from transactions import PortfolioError


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "examples" / "statement"
FILES = [(FOLDER / f).read_bytes() for f in ("fills.csv", "closes.csv", "balances.csv")]
PROJECT = save_statement_snapshot("USD", 0., *FILES, [5], True)


def state_for(action, **fields):
    return {"library_session": "one", KEY: {"event": dict(session="one", action=action, **fields)}}


class LibraryBridge(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Install Node 20+ to run the browser encryption tests")
    def test_browser_encryption_and_storage(self):
        major = int(subprocess.check_output(["node", "-p", "process.versions.node.split('.')[0]"], text=True))
        if major < 20:
            self.skipTest("Node 20+ is required for the browser encryption tests")
        subprocess.run(["node", "--test", "tests/accounts.test.mjs"], cwd=ROOT, check=True)

    def test_only_the_exact_requested_snapshot_is_returned(self):
        data = snapshot_data("Brokerage statement", PROJECT, None)
        self.assertNotIn("snapshot", data)
        fingerprint = data["fingerprint"]
        state = state_for("save", fingerprint=fingerprint)
        handle_event(state, None)
        saved = snapshot_data("Brokerage statement", PROJECT, state.pop("library_request"))
        self.assertEqual(saved["snapshot"].encode(), PROJECT)
        self.assertNotIn("snapshot", snapshot_data("Brokerage statement", PROJECT + b" ", fingerprint))
        self.assertNotIn("snapshot", snapshot_data("Transaction log", None, fingerprint))
        self.assertNotIn("snapshot", snapshot_data("Home", None, None))
        self.assertFalse(snapshot_data("Brokerage statement", b"", None)["fingerprint"])

    def test_late_events_from_old_session_cannot_replace_or_clear_new_session(self):
        restore = Mock()
        for action in ("open", "signout", "save"):
            state = state_for(action, snapshot=PROJECT.decode())
            state["library_session"] = "another"
            state["analysis"] = object()
            old = state.copy()
            handle_event(state, restore)
            self.assertEqual(state, old)
        restore.assert_not_called()

    def test_open_validates_included_history_and_keeps_offline_price_source(self):
        def restore(filename, blob, *, snapshot_only):
            self.assertTrue(snapshot_only)
            project = open_project(blob, snapshot_only=snapshot_only)
            self.assertEqual(project.skipped, [5])
            self.assertEqual(project.files["fills.csv"], FILES[0])

        state = state_for("open", snapshot=PROJECT.decode())
        handle_event(state, restore)
        self.assertEqual(state["library_result"], "opened")
        for body in (b"{}", b'{"format":"portfolio-visualizer-comparison"}', PROJECT.replace(b'"version":2', b'"version":999')):
            with self.assertRaises(PortfolioError):
                open_project(body, snapshot_only=True)

    def test_malformed_and_oversize_messages_never_reach_the_workspace(self):
        restore = Mock()
        with patch("accounts.LIMIT", 16):
            for source in ("", None, {}, 42, "x" * 17, "€" * 8, "\ud800"):
                state = state_for("open", snapshot=source)
                handle_event(state, restore)
                self.assertEqual(state["library_result"], "invalid")
            result = snapshot_data("Brokerage statement", PROJECT, None)
            self.assertIsNone(result["fingerprint"])
            self.assertNotIn("snapshot", result)
        restore.assert_not_called()

    def test_failed_open_keeps_the_previous_workspace(self):
        state = state_for("open", snapshot="broken")
        state["workspace"] = "Transaction log"
        handle_event(state, lambda *args, **kw: state.update(project_error="Unreadable"))
        self.assertEqual(state["library_result"], "invalid")
        self.assertEqual(state["workspace"], "Transaction log")

    def test_signout_discards_private_data_in_both_workspaces(self):
        state = state_for("signout")
        state.update(retained_prices_3=b"private", editor_draft="draft", analysis="result",
                     lab_fills_history=["private"], skip_fills_demo=[4], workspace="Transaction log")
        handle_event(state, None)
        self.assertEqual(state, {"workspace": "Home"})

    @patch("accounts._library")
    @patch("market_data.yf.download", side_effect=AssertionError("Unexpected quote request"))
    def test_demo_changes_and_unmatched_statement_do_not_reuse_old_snapshot(self, fetch, library):
        app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30).run()
        self.assertIsNone(library.call_args.kwargs["data"]["fingerprint"])
        app.button(key="offline_demo").click().run()
        before = library.call_args.kwargs["data"]
        self.assertTrue(before["fingerprint"])
        self.assertNotIn("snapshot", before)
        app.button(key="demo_trade_4").click().run()
        after = library.call_args.kwargs["data"]
        self.assertEqual(before["session"], after["session"])
        self.assertNotEqual(before["fingerprint"], after["fingerprint"])
        app.radio(key="statement_source").set_value("Upload my CSVs").run()
        for name, content in zip(("fills.csv", "closes.csv", "balances.csv"), FILES, strict=True):
            bad = content.replace(b"Holding,DEMO,2", b"Holding,DEMO,3")
            app.file_uploader(key="statement_" + name).upload(name, bad, "text/csv").run()
        self.assertFalse(app.exception)
        self.assertIn("Match the statement", library.call_args.kwargs["data"]["notice"])
        self.assertIsNone(library.call_args.kwargs["data"]["fingerprint"])
        fetch.assert_not_called()
