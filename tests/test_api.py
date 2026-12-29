import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid4

import chromadb
import httpx
import pymupdf
from fastapi.testclient import TestClient
from zai.core._errors import APIConnectionError, APITimeoutError

from app.api.documents import MAX_FILE_SIZE
from main import app


class ApiCase(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        state = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("app.services.catalog.DB_PATH", state / "catalog.sqlite3"))
        self.enterContext(patch("app.services.vector_store.CHROMA_DIR", state / "legacy"))
        self.enterContext(patch("app.api.documents.UPLOAD_DIR", self.directory))
        self.enterContext(patch.dict(os.environ, RAG_MAX_DISTANCE="0.65"))
        self.client = self.enterContext(TestClient(app))
        self.enterContext(patch("app.services.embedding.ZhipuAiClient", side_effect=AssertionError))
        self.enterContext(patch("app.services.llm.ZhipuAiClient", side_effect=AssertionError))
        self.enterContext(patch("app.services.vector_store.chromadb.PersistentClient", side_effect=AssertionError))

    def check_error(self, response, status, code):
        self.assertEqual(response.status_code, status)
        body = response.json()
        self.assertEqual(body["code"], code)
        self.assertEqual(body["request_id"], response.headers["X-Request-ID"])
        self.assertEqual(UUID(body["request_id"]).version, 4)
        self.assertNotIn("SECRET", response.text)


class BasicTests(ApiCase):
    def test_basics(self):
        self.assertEqual(self.client.get("/").json()["message"], "RAG Knowledge Base is running!")
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/docs").status_code, 200)
        schema = self.client.get("/openapi.json").json()
        ask = schema["paths"]["/rag/ask"]["post"]
        self.assertIn("422", ask["responses"])
        self.assertIn("AskResponse", schema["components"]["schemas"])
        self.check_error(self.client.get("/missing"), 404, "HTTP_404")

    def test_concurrent_ids(self):
        with ThreadPoolExecutor(4) as pool:
            responses = list(pool.map(self.client.get, ["/health", "/missing"] * 4))
        self.assertEqual(len({r.headers["X-Request-ID"] for r in responses}), 8)
        for r in responses[1::2]:
            self.check_error(r, 404, "HTTP_404")


class DocumentTests(ApiCase):
    def upload(self, name="example.txt", content=b"abc"):
        return self.client.post("/documents/upload", files={"file": (name, content)})

    def test_txt_preview(self):
        data = self.upload("example.TXT", b"x" * 5300).json()
        name = data["saved_filename"]
        self.assertEqual(UUID(name[:-4]).version, 4)
        self.assertEqual(data["file_size"], 5300)
        self.assertEqual((self.directory / name).read_bytes(), b"x" * 5300)
        parsed = self.client.post("/documents/parse/" + name).json()
        self.assertEqual(len(parsed["text"]), 5000)
        self.assertIsNone(parsed["page_count"])
        result = self.client.post("/documents/process/" + name).json()
        self.assertEqual(result["chunk_count"], 13)
        self.assertEqual(len(result["chunks"]), 10)
        self.assertEqual(result["chunks"][1]["start_char"], 400)

    def test_pdf(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 80), "report")
            name = self.upload("demo.pdf", pdf.tobytes()).json()["saved_filename"]
        result = self.client.post("/documents/parse/" + name).json()
        self.assertEqual(result["page_count"], 1)
        self.assertIn("report", result["text"])

    def test_format_and_paths(self):
        self.check_error(self.upload("bad.exe"), 400, "UNSUPPORTED_FORMAT")
        for action in ("parse", "process", "index"):
            url = "/documents/" + action + "/"
            self.check_error(self.client.post(url + "missing.txt"), 404, "DOCUMENT_NOT_FOUND")
            for name in ("..%5Csecret.txt", "CON.txt", "a%3Ab.txt"):
                self.check_error(self.client.post(url + name), 400, "INVALID_FILENAME")
            self.check_error(self.client.post(url + "bad.zip"), 400, "UNSUPPORTED_FORMAT")

    def test_limit(self):
        self.check_error(self.upload(content=b"x" * (MAX_FILE_SIZE + 1)), 413, "FILE_TOO_LARGE")
        self.assertFalse(list(self.directory.iterdir()))
        self.assertEqual(self.upload(content=b"x" * MAX_FILE_SIZE).status_code, 200)

    def test_cleanup_on_error(self):
        with patch("starlette.datastructures.UploadFile.read", side_effect=[b"x", OSError("SECRET")]):
            self.check_error(self.upload(), 500, "INTERNAL_ERROR")
        self.assertFalse(list(self.directory.iterdir()))

    def test_bad_documents(self):
        with patch("app.services.document_processor.embed_texts") as embed:
            for filename, data, status, code in [
                ("a.txt", b"   ", 422, "EMPTY_DOCUMENT"),
                ("a.txt", b"\xff", 400, "INVALID_ENCODING"),
                ("a.pdf", b"", 422, "INVALID_DOCUMENT"),
            ]:
                name = self.upload(filename, data).json()["saved_filename"]
                self.check_error(self.client.post("/documents/index/" + name), status, code)
            embed.assert_not_called()

    @patch("app.services.vector_store.managed_collection")
    @patch("app.services.document_processor.embed_texts", return_value=[[0.1] * 1024])
    def test_index_and_repeat(self, embed, collection):
        upload = self.upload().json()
        name = upload["saved_filename"]
        for key in ("document_id", "version_id"):
            self.assertEqual(UUID(upload[key]).version, 4)
        db = collection.return_value
        db.get.side_effect = lambda **kwargs: {"ids": kwargs.get("ids", [])}
        for i in range(2):
            result = self.client.post("/documents/index/" + name).json()
            self.assertTrue(result["collection_name"].startswith("rag_versions_"))
            self.assertEqual(result, dict(filename=name, page_count=None, char_count=3, chunk_count=1,
                                          stored_count=1-i, reused=bool(i), status="success",
                                          document_id=upload["document_id"], version_id=upload["version_id"],
                                          collection_name=result["collection_name"]))
        self.assertEqual(embed.call_count, 1)
        calls = collection.return_value.upsert.call_args_list
        self.assertEqual([c.kwargs["ids"] for c in calls], [[result["version_id"] + "_0"]])
        collection.return_value.upsert.side_effect = RuntimeError("SECRET")
        self.check_error(self.client.post("/documents/index/" + name + "?strategy=recursive"), 500, "DATABASE_ERROR")

    def test_in_memory_round_trip(self):
        # 使用独立内存集合，实际执行 upsert、count 和 query。
        db = chromadb.EphemeralClient()
        collection = db.create_collection("offline_" + uuid4().hex, embedding_function=None)
        self.addCleanup(db.delete_collection, collection.name)
        vectors = [[1.0] + [0.0] * 1023]
        with (
            patch("app.services.vector_store.managed_collection", return_value=collection),
            patch("app.services.retriever.managed_collection", return_value=collection),
            patch("app.services.document_processor.embed_texts", return_value=vectors),
            patch("app.services.retriever.embed_texts", return_value=vectors),
            patch("app.services.rag_service.generate_answer",
                  return_value=dict(answer="abc[资料1]", model="mock", usage=None)),
        ):
            name = self.upload().json()["saved_filename"]
            for _ in range(2):
                self.assertEqual(self.client.post("/documents/index/" + name).status_code, 200)
            self.assertEqual(collection.count(), 1)
            result = self.client.post("/rag/ask", json={"question": "abc"}).json()
            self.assertEqual(result["cited_sources"][0]["source"], name)

    def test_embedding_failure(self):
        name = self.upload().json()["saved_filename"]
        error = APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        with patch("app.services.document_processor.embed_texts", side_effect=error):
            self.check_error(self.client.post("/documents/index/" + name), 502, "EMBEDDING_ERROR")


class RagTests(ApiCase):
    def setUp(self):
        super().setUp()
        self.db = self.enterContext(patch("app.services.retriever.get_collection")).return_value
        self.db.count.return_value = 5
        self.db.query.return_value = {
            "ids": [["1", "2"]], "documents": [["SECRET", "example"]],
            "distances": [[0.2, 0.65]],
            "metadatas": [[{"source": "a.txt", "chunk_index": i} for i in range(2)]],
        }
        self.embed = self.enterContext(patch("app.services.retriever.embed_texts", return_value=[[0.1] * 1024]))
        self.chat = self.enterContext(patch("app.services.rag_service.generate_answer"))
        self.chat.return_value = dict(answer="报告[资料2][资料2][资料9]", model="mock",
                                      usage=dict(prompt_tokens=10, completion_tokens=2, total_tokens=12))

    def ask(self):
        return self.client.post("/rag/ask", json={"question": "  SECRET  "})

    def test_validation(self):
        invalid = [{}, {"question": "q", "path": "file"}]
        invalid += [{"question": q} for q in ("", "  \t", 2, None, "a" * 2001)]
        invalid += [{"question": "q", "top_k": k} for k in (0, -1, 21, "3", True, False, 2.0, None)]
        for body in invalid:
            with self.subTest(body=body):
                self.check_error(self.client.post("/rag/ask", json=body), 422, "INVALID_REQUEST")
        self.db.count.assert_not_called()
        for k in (1, 20):
            r = self.client.post("/rag/ask", json={"question": "q" * 2000, "top_k": k})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(self.db.query.call_args.kwargs["n_results"], min(5, k))

    def test_answer_and_logs(self):
        with self.assertLogs("rag", "INFO") as logs:
            r = self.ask()
        result = r.json()
        self.assertEqual(result["question"], "SECRET")
        self.assertTrue(result["llm_called"])
        self.assertEqual(self.db.query.call_args.kwargs["n_results"], 3)
        self.assertEqual(result["cited_sources"], [result["retrieved_sources"][1]])
        self.assertEqual(result["invalid_citations"], [9])
        output = str(logs.output)
        self.assertNotIn("SECRET", output)
        for text in (r.headers["X-Request-ID"], "total_tokens=12", "duration_ms=", "path=/rag/ask"):
            self.assertIn(text, output)

    def test_no_citation(self):
        self.chat.return_value.update(answer="没有标注", usage=None)
        result = self.ask().json()
        self.assertTrue(result["retrieved_sources"])
        self.assertEqual(result["cited_sources"], [])
        self.assertEqual(result["invalid_citations"], [])
        self.assertIsNone(result["usage"])

    def test_rejections(self):
        fields = self.ask().json().keys()
        self.chat.reset_mock()
        self.db.query.return_value["distances"] = [[0.66, 0.9]]
        for count in (5, 0):
            self.db.count.return_value = count
            self.embed.reset_mock()
            r = self.ask()
            self.assertEqual(r.status_code, 200)
            result = r.json()
            self.assertEqual(fields, result.keys())
            self.assertFalse(result["llm_called"])
            self.assertIsNone(result["model"])
            self.assertIsNone(result["usage"])
            for key in ("retrieved_sources", "cited_sources", "invalid_citations"):
                self.assertEqual(result[key], [])
            self.chat.assert_not_called()
            if not count:
                self.embed.assert_not_called()

    def test_model_errors(self):
        request = httpx.Request("POST", "https://example.invalid")
        self.chat.side_effect = APITimeoutError(request)
        self.check_error(self.ask(), 504, "MODEL_TIMEOUT")
        self.chat.side_effect = APIConnectionError(request=request)
        self.check_error(self.ask(), 502, "CHAT_ERROR")
        self.embed.side_effect = httpx.ReadTimeout("SECRET")
        self.check_error(self.ask(), 504, "MODEL_TIMEOUT")

    def test_db_failure(self):
        self.db.query.side_effect = RuntimeError("SECRET")
        self.check_error(self.ask(), 500, "DATABASE_ERROR")
        self.chat.assert_not_called()

    def test_unexpected_error(self):
        with patch("app.api.rag.ask_question", side_effect=ValueError("SECRET")), self.assertLogs("rag") as logs:
            self.check_error(self.ask(), 500, "INTERNAL_ERROR")
        self.assertNotIn("SECRET", str(logs.output))

