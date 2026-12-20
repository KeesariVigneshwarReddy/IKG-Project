import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd


def page(cursor=None):
    result = Mock(status_code=200)
    result.json.return_value = {
        "tweets": [{"id": "123", "text": "paper", "entities": {
            "hashtags": [{"text": "ML"}], "user_mentions": [{"screen_name": "desk"}],
            "urls": [{"expanded_url": "https://example.org"}]}}],
        "has_next_page": bool(cursor), "next_cursor": cursor,
    }
    return result


@patch.dict(os.environ, {"API_KEY": "old", "BLIPBIRD_API_KEY": "new"}, clear=True)
@patch("dotenv.load_dotenv")
@patch("requests.get")
class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.script = Path(__file__).with_name("collect_data.py").resolve()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)
        self.csv = Path("response2.csv")

    def collect(self, *args):
        with patch.object(sys, "argv", ["collect_data.py", *args]):
            runpy.run_path(str(self.script))

    def test_first_page_and_explicit_continuation(self, get, dotenv):
        get.return_value = page("next")
        with patch("rich.prompt.Prompt.ask", return_value="no") as ask:
            self.collect("--blipbird")
        self.assertEqual(ask.call_args.kwargs["default"], "no")
        get.assert_called_once()
        self.assertEqual(get.call_args.args[0], "https://api.blipbird.com/twitter/tweet/advanced_search")
        self.assertEqual(get.call_args.kwargs["headers"]["X-API-Key"], "new")
        self.assertFalse(get.call_args.kwargs["allow_redirects"])
        row = pd.read_csv(self.csv).iloc[0]
        self.assertEqual((row.hashtags, row.user_mentions, row.urls), ("ML", "desk", "https://example.org"))

    def test_later_failure_preserves_csv(self, get, dotenv):
        self.csv.write_text("original")
        for second in (Mock(status_code=429), page("next")):
            get.side_effect = [page("next"), second]
            with patch("rich.prompt.Prompt.ask", return_value="yes"), self.assertRaises(SystemExit):
                self.collect("--blipbird")
            self.assertEqual(get.call_args.kwargs["params"]["cursor"], "next")
            self.assertEqual(self.csv.read_text(), "original")

    def test_no_implicit_switch(self, get, dotenv):
        get.return_value = Mock(status_code=410)
        with self.assertRaisesRegex(SystemExit, "410"):
            self.collect()
        self.assertEqual(get.call_args.kwargs["headers"]["X-API-Key"], "old")
        self.assertEqual(get.call_args.args[0], "https://api.twitterapi.io/twitter/tweet/advanced_search")
        del os.environ["BLIPBIRD_API_KEY"]
        with self.assertRaises(SystemExit):
            self.collect("--blipbird")
        get.assert_called_once()
