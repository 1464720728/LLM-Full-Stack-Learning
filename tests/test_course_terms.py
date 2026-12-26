import io
from contextlib import redirect_stdout
from pathlib import Path
import unittest

from tools.course import ROOT, catalog, glossary, lookup_term, main


class TermTests(unittest.TestCase):
    def test_glossary_links_match_catalog_and_cover_tracks(self):
        course = {row["id"]: row["path"] for row in catalog()[1]}
        entries = list(glossary())
        self.assertEqual({row[2][0] for row in entries}, set("FARMSK"))
        self.assertEqual(len(entries), (ROOT / "docs/TERMS.md").read_text(encoding="utf-8").count("](../books/"))
        for names, example, ident, path in entries:
            self.assertTrue(names and example)
            self.assertEqual(path, course[ident])
            self.assertTrue((ROOT / Path(path).parent / "READING_REVIEW.md").is_file())

    def test_alias_exact_first_then_substring(self):
        for query, ident in [("KV", "M06"), (" loop transformer ", "M18"),
                             ("m4", "M19"), ("幂等", "A10"), ("步长", "K01"),
                             ("RAG", "R06"), ("K", "M03")]:
            self.assertEqual([x[2] for x in lookup_term(query)], [ident])
        self.assertEqual(lookup_term("词表里没有这项"), [])
        with self.assertRaises(ValueError):
            lookup_term("   ")

    def test_command_prints_chapter_or_search_fallback(self):
        for query, expected in [("GLM-5.4", "18-loop-transformer.md"),
                                ("没有这个名词", "course.py search")]:
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["term", query]), 0)
            self.assertIn(expected, output.getvalue())
