import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chromadb
import pymupdf

from app.services.document_parser import parse_document
from app.services.document_processor import process_document
from tests import test_api


def sample_pdf():
    with pymupdf.open() as pdf:
        for text in ("", "repeat", "", "repeat", ""):
            page = pdf.new_page()
            if text:
                page.insert_text((60, 60), text)
        return pdf.tobytes()


class PageOffsetTests(unittest.TestCase):
    def test_page_boundaries_and_overlap(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "repeat.pdf"
            path.write_bytes(sample_pdf())
            parsed = parse_document(path)
            text = parsed["text"]
            for page in parsed["pages"]:
                self.assertEqual(text[page["start_char"]:page["end_char"]], page["text"])
            self.assertEqual(text, "\nrepeat\n\n\nrepeat\n\n")
            for strategy in ("fixed", "recursive"):
                chunks = process_document(path, 9, 0, strategy)["chunks"]
                self.assertEqual([(c["start_page"], c["end_page"]) for c in chunks],
                                 [(2, 2), (4, 4)])
                for c in chunks:
                    self.assertEqual(text[c["start_char"]:c["end_char"]], c["text"])
                    self.assertIsNone(c["original_filename"])
            chunks = process_document(path, 8, 2)["chunks"]
            self.assertEqual(chunks[-1]["end_page"], 4)
            self.assertEqual(chunks[1]["start_page"], 4)
            self.assertEqual(chunks[1]["start_char"], 7)

    def test_old_txt_normalized_offsets(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.txt"
            path.write_bytes(b"\xef\xbb\xbf  \r\nsame\rsame\r\n")
            parsed = parse_document(path)
            self.assertEqual(parsed["text"], "  \nsame\nsame\n")
            chunks = process_document(path, 5, 0)["chunks"]
            self.assertEqual([c["start_char"] for c in chunks], [3, 8])
            self.assertTrue(all(c["start_page"] is None for c in chunks))
            self.assertIsNone(chunks[0]["original_filename"])


class SourceApiTests(test_api.ApiCase):
    def upload(self, name, body):
        r = self.client.post("/documents/upload", files={"file": (name, body)})
        self.assertEqual(r.status_code, 200)
        return r.json()["saved_filename"]

    def roundtrip(self, saved, query=""):
        with chromadb.EphemeralClient() as db:
            collection = db.create_collection("sources_" + saved.split(".")[0], embedding_function=None)
            vector = [[1.0] + [0.0] * 1023]
            with (
                patch("app.services.vector_store.managed_collection", return_value=collection),
                patch("app.services.retriever.managed_collection", return_value=collection),
                patch("app.services.document_processor.embed_texts", return_value=vector),
                patch("app.services.retriever.embed_texts", return_value=vector),
                patch("app.services.rag_service.generate_answer",
                      return_value=dict(model="mock", answer="结论[资料1]", usage=None)),
            ):
                r = self.client.post("/documents/index/" + saved + query)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(collection.count(), 1)
                stored = collection.get(include=["metadatas"])["metadatas"][0]
                self.assertNotIn("text", stored)
                self.assertNotIn("embedding", stored)
                answer = self.client.post("/rag/ask", json={"question": "q"}).json()
                self.assertEqual(answer["retrieved_sources"], answer["cited_sources"])
                citation = answer["cited_sources"][0]
                for key in ("document_id", "version_id"):
                    self.assertEqual(citation[key], r.json()[key])
                for key, value in stored.items():
                    self.assertEqual(citation[key], value)
                db.delete_collection(collection.name)
                return citation

    def test_cross_page_pdf(self):
        name = "跨页说明.PDF"
        saved = self.upload(name, sample_pdf())
        query = "?strategy=recursive&chunk_size=40&overlap=5"
        preview = self.client.post("/documents/process/" + saved + query).json()["chunks"][0]
        citation = self.roundtrip(saved, query)
        self.assertEqual((citation["start_page"], citation["end_page"]), (2, 4))
        self.assertEqual(citation["original_filename"], name)
        self.assertEqual(citation["saved_filename"], saved)
        self.assertEqual(citation["source"], saved)
        self.assertEqual(citation["chunk_strategy"], "recursive")
        self.assertEqual((citation["chunk_size"], citation["overlap"]), (40, 5))
        self.assertEqual(citation["offset_reference"], "parsed_text")
        text = parse_document(self.directory / saved)["text"]
        self.assertEqual(text[citation["start_char"]:citation["end_char"]], "repeat\n\n\nrepeat")
        for field in preview.keys() - {"text", "document_id", "version_id"}:
            self.assertEqual(preview[field], citation[field])

    def test_txt_default_and_independent_upload_names(self):
        saved = self.upload("notes.txt", b"  abc  ")
        other = self.upload("notes.txt", b"xyz")
        self.assertNotEqual(saved, other)
        citation = self.roundtrip(saved)
        self.assertEqual(citation["original_filename"], "notes.txt")
        self.assertEqual(citation["saved_filename"], saved)
        self.assertEqual((citation["start_char"], citation["end_char"]), (2, 5))
        self.assertEqual((citation["chunk_size"], citation["overlap"]), (500, 100))
        self.assertEqual(citation["chunk_strategy"], "fixed")
        self.assertIsNone(citation["start_page"])
        self.assertIsNone(citation["end_page"])

    def test_unknown_legacy_fields(self):
        with (
            patch("app.services.retriever.get_collection") as collection,
            patch("app.services.retriever.embed_texts", return_value=[[.1] * 1024]),
            patch("app.services.rag_service.generate_answer",
                  return_value=dict(model="mock", answer="[资料1]", usage=None)),
        ):
            collection.return_value.count.return_value = 1
            collection.return_value.query.return_value = {
                "documents": [["old"]], "ids": [["old_2"]], "distances": [[.1]],
                "metadatas": [[dict(source="old.pdf", chunk_index=2, start_char=10, end_char=13)]],
            }
            result = self.client.post("/rag/ask", json={"question": "q"}).json()
            citation = result["cited_sources"][0]
            self.assertEqual(citation["source"], "old.pdf")
            self.assertEqual(citation["start_char"], 10)
            for field in ("original_filename", "saved_filename", "offset_reference", "start_page",
                          "end_page", "chunk_strategy", "chunk_size", "overlap"):
                self.assertIsNone(citation[field])

    def test_invalid_options(self):
        saved = self.upload("a.txt", b"abc")
        for action in ("process", "index"):
            for params in ("strategy=foo", "chunk_size=0", "overlap=-1", "chunk_size=5&overlap=5"):
                response = self.client.post(f"/documents/{action}/{saved}?{params}")
                self.check_error(response, 422, "INVALID_REQUEST")

    def test_upload_metadata_failure(self):
        with patch("app.services.catalog.register", side_effect=OSError):
            r = self.client.post("/documents/upload", files={"file": ("example.txt", b"x")})
        self.check_error(r, 500, "INTERNAL_ERROR")
        self.assertFalse(list(self.directory.iterdir()))
