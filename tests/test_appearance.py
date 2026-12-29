"""Guard the two chart views and the public build indicator."""

import tempfile
import tomllib
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from release import build_id


ROOT = Path(__file__).resolve().parents[1]


class AppearanceTests(unittest.TestCase):
    def test_chart_measure_does_not_change_selected_trades_or_balances(self):
        app = AppTest.from_file(str(ROOT / "merhaba.py"), default_timeout=30).run()
        app.button(key="offline_demo").click().run()
        expected = ["+21.00 USD", "-2.48 pp", "1,067.50 USD", "1,088.50 USD"]
        for measure in ["Balance", "Performance per 100"]:
            app.radio(key="statement_measure").set_value(measure).run()
            self.assertFalse(app.exception)
            self.assertEqual([m.value for m in app.metric], expected)
            self.assertEqual(app.multiselect[0].value, [5])
        app.multiselect[0].set_value([]).run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["1,067.50 USD", "-2.27%"])

    def test_themes_and_style_are_part_of_release(self):
        theme = tomllib.loads((ROOT / ".streamlit/config.toml").read_text())["theme"]
        self.assertNotEqual(theme["dark"]["backgroundColor"], theme["light"]["backgroundColor"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / ".streamlit").mkdir()
            for path in ("requirements.txt", ".streamlit/config.toml", "portfolio.css"):
                (root / path).touch()
            (root / "replay_ui").mkdir()
            (root / "ui").mkdir()
            for path in ("portfolio.css", ".streamlit/config.toml", "replay_ui/player.css",
                         "replay_ui/player.js", "replay_ui/player.html",
                         "ui/sound.css", "ui/sound.js", "ui/sound.html", "ui/accounts.html", "ui/accounts.js",
                         "ui/accounts.css", "ui/puter.js", "ui/vault.mjs"):
                old = build_id(root)
                (root / path).write_text("changed")
                self.assertNotEqual(build_id(root), old)
