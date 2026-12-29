import random
import unittest

from app.services.chunker import chunk_text, indexable_chunks


class RecursiveChunkTests(unittest.TestCase):
    def check_windows(self, text, size, overlap, strategy="recursive"):
        chunks = chunk_text(text, size, overlap, strategy)
        if not text.strip():
            self.assertEqual(chunks, [])
            return chunks
        start = len(text) - len(text.lstrip())
        recovered = []
        for i, chunk in enumerate(chunks):
            self.assertEqual(chunk["chunk_index"], i)
            self.assertEqual(chunk["start_char"], start)
            end = chunk["end_char"]
            self.assertEqual(chunk["text"], text[start:end])
            self.assertLessEqual(end - start, size)
            self.assertGreater(end - start, overlap if i else 0)
            recovered.append(chunk["text"][overlap if i else 0:])
            start = end - overlap
        self.assertEqual("".join(recovered), text.strip())
        return chunks

    def test_empty_short_and_offsets(self):
        for strategy in ("fixed", "recursive"):
            for text in ("", " \t\n", "\u3000\r\n"):
                self.check_windows(text, 20, 3, strategy)
            chunks = self.check_windows("\t  你好 🌸  \n", 20, 3, strategy)
            self.assertEqual((chunks[0]["start_char"], chunks[0]["end_char"]), (3, 7))

    def test_no_punctuation_long_and_extreme_overlap(self):
        text = "甲" * 100000
        chunks = self.check_windows(text, 500, 100)
        self.assertEqual(chunks, chunk_text(text))
        self.check_windows("x" * 3000, 7, 6)
        self.check_windows("标题\n" + "x" * 2000, 500, 100)
        self.check_windows("甲。乙？！a.b", 1, 0)

    def test_priority_and_closing_quotes(self):
        for prefix, tail in [
            ("段落一。\n\n", "继续\n句末。"),
            ("第一行\r\n", "第二句。"),
            ("第一句。English!", " Next"),
            ('She said "Yes."', " 接下来"),
            ("小数 3.14 合法。", "value"),
            ("Done.", "下一段"),
        ]:
            with self.subTest(prefix=prefix):
                chunks = self.check_windows(prefix + tail + "很长" * 8, len(prefix + tail), 2)
                self.assertEqual(chunks[0]["text"], prefix)

    def test_repeated_mixed_text_and_newlines(self):
        for separator in ["\r\n\r\n", "\n \n", "\r", "\u2028", "\u2029", "\x85", "\f"]:
            segment = "重复 A. 好！" + separator
            text = "  " + segment * 80
            chunks = self.check_windows(text, len(segment) + 2, 0)
            self.assertEqual(chunks[0]["text"], segment)
            self.assertEqual(chunks[1]["start_char"], 2 + len(segment))

    def test_internal_blank_windows(self):
        text = "a" + " " * 900 + "z"
        for strategy in ("fixed", "recursive"):
            self.check_windows(text, 20, 5, strategy)
            chunks = indexable_chunks(text, 20, 5, strategy)
            self.assertTrue(all(c["text"].strip() for c in chunks))
            self.assertEqual(chunks[-1]["end_char"], len(text))
            self.assertEqual([c["chunk_index"] for c in chunks], list(range(len(chunks))))

    def test_random_round_trip(self):
        rng = random.Random(42)
        for _ in range(150):
            text = "".join(rng.choices("abc.。!?好👋\t \r\n\u2028", k=180))
            size = rng.randint(1, 50)
            self.check_windows(text, size, rng.randrange(size))

    def test_bad_options(self):
        for size, overlap in [(0, 0), (-1, 0), (10, -1), (8, 8), (1, 2),
                              (True, 0), (10, False), (3.1, 1), (2, 1.0)]:
            for strategy in ("fixed", "recursive"):
                with self.assertRaises(ValueError):
                    chunk_text("", size, overlap, strategy)
        with self.assertRaises(ValueError):
            chunk_text("abc", strategy="unknown")
