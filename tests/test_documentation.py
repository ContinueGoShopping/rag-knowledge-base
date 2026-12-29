"""Check public documentation from the repository alone, without fetching URLs."""
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


class DocumentationTests(unittest.TestCase):
    def test_local_links_and_images(self):
        for page in [README, *(ROOT / "docs").rglob("*.md")]:
            source = page.read_text(encoding="utf-8")
            for href in re.findall(r"\]\(([^)]+)\)", source):
                url = urlsplit(href)
                if url.scheme or url.netloc:
                    continue
                with self.subTest(page=page.name, href=href):
                    # Catch case-only mistakes even on Windows before publishing to Linux.
                    target = page.parent if url.path else page
                    for part in Path(unquote(url.path)).parts:
                        if part == "..":
                            target = target.parent
                            self.assertTrue(target.is_relative_to(ROOT))
                            continue
                        self.assertNotEqual(part, ".local_docs")
                        self.assertIn(part, {entry.name for entry in target.iterdir()})
                        target = target / part
                    self.assertTrue(target.resolve().is_relative_to(ROOT) and target.exists())
                    if url.fragment:
                        text = target.read_text(encoding="utf-8")
                        self.assertIn(f'id="{url.fragment}"', text)

    def test_readme_holdout_metrics(self):
        public = json.loads((ROOT / "ui/results.json").read_bytes())
        params = json.loads((ROOT / "docs/evaluation_parameters.json").read_bytes())
        self.assertEqual(public["version"], params["dataset_sha256"])
        rows = re.findall(r"^\| [A-E] .*", README.read_text(encoding="utf-8"), re.MULTILINE)
        strategies = public["summaries"]["test"]["strategies"]
        self.assertEqual(len(strategies), 5)
        keys = ("recall_at_k", "hit_at_k", "mrr_at_k", "hit_at_1")
        for row, result in zip(rows, strategies, strict=True):
            with self.subTest(strategy=row.split("|")[1]):
                self.assertEqual(re.findall(r"\d+\.\d+%", row),
                                 [f"{result[key]:.2%}" for key in keys])
                self.assertIn(f"{result['multi_complete']}/{result['multi_count']}", row)
