"""Offline fault injection against real SQLite and isolated Chroma collections."""
import hashlib
import json
import os
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import chromadb
from fastapi.testclient import TestClient

from app.api import documents
from app.services import catalog, document_lifecycle as lifecycle, embedding, retriever, vector_store
from app.services.vector_store import VectorIndex
from main import app

OPTIONS = dict(strategy="fixed", chunk_size=500, overlap=100)


def encode(texts, *, model, dimensions):
    # Old/deleted chunks are nearer to the query than the new or unaffected ones.
    return [[0.0 if t.startswith("A") else .5] + [0.0] * (dimensions - 1) for t in texts]


def wait_for_chroma_release(directory):
    # Chroma 1.5.9 can return from close() before native SQLite handles close.
    if sys.platform != "win32":
        return
    import _winapi

    database = str(directory / "chroma.sqlite3")
    deadline = time.monotonic() + 5
    while True:
        try:
            # Zero sharing requires exclusive access without modifying the file.
            handle = _winapi.CreateFile(database, _winapi.FILE_GENERIC_READ, 0, 0,
                                        _winapi.OPEN_EXISTING, 0, 0)
        except PermissionError as exc:
            if exc.winerror != 32 or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)
        else:
            _winapi.CloseHandle(handle)
            return


def interrupted_worker(root):
    """Terminate the child after its second Chroma write, before SQLite publication."""
    from app.services import document_processor
    root = Path(root)
    catalog.DB_PATH = root / "managed" / "catalog.sqlite3"
    vector_store.CHROMA_DIR = root / "legacy"
    document_processor.embed_texts = encode
    source = root / "sample.txt"
    source.write_bytes(b"Alpha")
    doc = catalog.register(source.name, source.name, lifecycle.digest(source), 5)
    first = lifecycle.build(root, doc["document_id"], doc["version_id"], OPTIONS)
    catalog.publish = lambda *_: os._exit(23)
    lifecycle.build(root, doc["document_id"], first["version_id"], dict(OPTIONS, strategy="recursive"))


class RestartTests(unittest.TestCase):
    def test_process_exit_after_vector_write(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(catalog, "DB_PATH", root / "managed" / "catalog.sqlite3"))
        self.enterContext(patch.object(vector_store, "CHROMA_DIR", root / "legacy"))
        self.enterContext(patch.object(retriever, "embed_texts", side_effect=encode))
        self.addCleanup(vector_store.close_clients)
        code = ("import sys; from tests.test_document_lifecycle import interrupted_worker; "
                "interrupted_worker(sys.argv[1])")
        env = dict(os.environ, PYTHON_DOTENV_DISABLED="1", ANONYMIZED_TELEMETRY="FALSE", ZHIPU_API_KEY="")
        child = subprocess.run([sys.executable, "-B", "-c", code, str(root)], timeout=40,
                               cwd=Path(__file__).resolve().parents[1], env=env)
        self.assertEqual(child.returncode, 23)
        doc, = catalog.list_documents()
        self.assertEqual(doc["status"], "building")
        collection = vector_store.managed_collection(*vector_store.LEGACY_PROFILE)
        self.assertEqual(collection.count(), 2)
        lifecycle.recover()
        self.assertEqual(catalog.detail(doc["document_id"])["failure"], "INTERRUPTED")
        self.assertEqual(collection.count(), 1)
        hit, = retriever.retrieve_chunks("A")
        self.assertEqual(hit["version_id"], doc["active_version_id"])


class LifecycleCase(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.uploads = root / "uploads"
        self.enterContext(patch.object(documents, "UPLOAD_DIR", self.uploads))
        self.enterContext(patch.object(catalog, "DB_PATH", root / "managed" / "catalog.sqlite3"))
        self.enterContext(patch.object(vector_store, "CHROMA_DIR", root / "legacy"))
        self.enterContext(patch("app.services.embedding.ZhipuAiClient", side_effect=AssertionError))
        self.enterContext(patch("app.services.llm.ZhipuAiClient", side_effect=AssertionError))
        self.embed = self.enterContext(patch("app.services.document_processor.embed_texts", side_effect=encode))
        self.query_embed = self.enterContext(patch.object(retriever, "embed_texts", side_effect=encode))
        vectors = root / "temporary_vectors"
        # Cleanups run in reverse order: stop the app, close Chroma, verify release, remove root.
        self.addCleanup(wait_for_chroma_release, vectors)
        self.db = self.enterContext(chromadb.PersistentClient(path=str(vectors)))
        self.collections = {}
        self.addCleanup(self.collections.clear)

        def collection(model, dimensions):
            name = vector_store.collection_name(model, dimensions)
            if name not in self.collections:
                self.collections[name] = self.db.create_collection(name, embedding_function=None)
            return self.collections[name]

        self.collection = collection(*vector_store.LEGACY_PROFILE)
        self.addCleanup(delattr, self, "collection")
        self.enterContext(patch.object(vector_store, "managed_collection", side_effect=collection))
        self.enterContext(patch.object(retriever, "managed_collection", side_effect=collection))
        self.client = self.enterContext(TestClient(app))

    def upload(self, text="Alpha", name="doc.txt"):
        r = self.client.post("/documents/upload", files={"file": (name, text.encode())})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def index(self, doc, params=""):
        r = self.client.post("/documents/index/" + doc["saved_filename"] + params)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def publish(self, text="Alpha"):
        doc = self.upload(text)
        self.index(doc)
        return doc

    def update(self, doc, text, expected=200):
        r = self.client.put("/documents/" + doc["document_id"], files={"file": ("revision.txt", text.encode())})
        self.assertEqual(r.status_code, expected, r.text)
        return r.json()

    def top(self):
        return retriever.retrieve_chunks("A", top_k=1, max_distance=.65)


class LifecycleTests(LifecycleCase):
    def test_hash_names_content_and_explicit_update(self):
        first = self.publish()
        again = self.upload(name="other.txt")
        second = self.upload("different")
        self.assertEqual(again["document_id"], first["document_id"])
        self.assertEqual(again["saved_filename"], first["saved_filename"])
        self.assertNotEqual(second["document_id"], first["document_id"])
        self.assertTrue(again["deduplicated"])
        self.assertTrue(self.index(again)["reused"])
        self.assertEqual(self.embed.call_count, 1)
        self.assertEqual(self.collection.count(), 1)
        self.assertEqual(len(self.client.get("/documents").json()), 2)
        info = self.client.get("/documents/" + first["document_id"]).json()
        self.assertEqual(info["sha256"], hashlib.sha256(b"Alpha").hexdigest())
        self.assertEqual({a["name"] for a in info["aliases"]}, {"doc.txt", "other.txt"})
        self.assertEqual(self.update(first, "different", 409)["code"], "DUPLICATE_DOCUMENT")
        self.assertEqual(len(list(self.uploads.iterdir())), 2)
        self.assertEqual(self.top()[0]["document_id"], first["document_id"])

    def test_concurrent_identical_upload_and_index(self):
        with ThreadPoolExecutor(6) as pool:
            docs = list(pool.map(lambda i: self.upload(name=f"{i}.txt"), range(6)))
        self.assertEqual(len({d["document_id"] for d in docs}), 1)
        self.assertEqual(sum(not d["deduplicated"] for d in docs), 1)
        self.assertEqual(len(list(self.uploads.iterdir())), 1)
        entered, release = Event(), Event()

        def wait(texts, **kwargs):
            entered.set()
            self.assertTrue(release.wait(15))
            return encode(texts, **kwargs)

        self.embed.side_effect = wait
        url = "/documents/index/" + docs[0]["saved_filename"]
        with ThreadPoolExecutor(6) as pool:
            job = pool.submit(self.index, docs[0])
            try:
                self.assertTrue(entered.wait(10))
                others = list(pool.map(lambda _: self.client.post(url), range(5)))
                self.assertTrue(all(r.status_code == 409 for r in others))
                self.assertEqual(self.embed.call_count, 1)
                self.assertEqual(self.top(), [])
                self.query_embed.assert_not_called()
                lifecycle.recover()  # must skip live owner
            finally:
                release.set()
            job.result()
        self.assertTrue(self.index(docs[0])["reused"])
        self.assertEqual(self.embed.call_count, 1)
        self.assertEqual(self.collection.count(), 1)

    def test_change_config_and_embedding_space(self):
        doc = self.publish("A" * 701)
        url = "/documents/" + doc["document_id"] + "/reindex"
        second = self.client.post(url + "?strategy=recursive&chunk_size=400&overlap=20").json()
        self.assertNotEqual(second["version_id"], doc["version_id"])
        self.assertEqual(self.top()[0]["chunk_strategy"], "recursive")
        with patch.object(embedding, "EMBEDDING_MODEL", "simulated"), patch.object(embedding, "EMBEDDING_DIMENSIONS", 128):
            third = self.client.post(url + "?strategy=recursive&chunk_size=400&overlap=20").json()
            self.assertNotEqual(third["version_id"], second["version_id"])
            self.assertEqual(self.top()[0]["version_id"], third["version_id"])
            self.assertEqual(self.query_embed.call_args.kwargs, dict(model="simulated", dimensions=128))
            self.assertEqual(self.collection.count(), 0)
        v = catalog.detail(doc["document_id"])["versions"][0]
        self.assertEqual((v["model"], v["dimensions"], v["overlap"]), ("simulated", 128, 20))

    def test_failed_rebuild_does_not_force_reembedding_active_content(self):
        doc = self.publish()
        with patch.object(self.collection, "upsert", side_effect=OSError):
            r = self.client.post("/documents/index/" + doc["saved_filename"] + "?strategy=recursive")
            self.assertEqual(r.status_code, 500)
        self.assertTrue(self.index(doc)["reused"])
        self.assertEqual(self.embed.call_count, 2)
        self.assertEqual(catalog.detail(doc["document_id"])["status"], "failed")
        self.assertEqual(self.top()[0]["version_id"], doc["version_id"])

    def test_delete_during_answer_generation(self):
        doc = self.publish()
        def generate(messages):
            lifecycle.delete(doc["document_id"])
            return dict(model="mock", answer="obsolete", usage=None)
        with patch("app.services.rag_service.generate_answer", side_effect=generate):
            response = self.client.post("/rag/ask", json={"question": "A"})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertNotIn("obsolete", response.text)
        self.assertIsNotNone(catalog.file_record(doc["saved_filename"].upper())["deleted_at"])

    def test_old_chunks_cannot_displace_active_top_k(self):
        doc = self.publish("A" * 1400)
        self.assertEqual(self.collection.count(), 4)
        with patch.object(VectorIndex, "remove", side_effect=OSError("SECRET")):
            new = self.update(doc, "Beta")
        self.assertEqual(new["document_id"], doc["document_id"])
        self.assertEqual(self.collection.count(), 5)
        self.assertEqual(self.top()[0]["text"], "Beta")
        self.assertEqual(self.top()[0]["original_filename"], "revision.txt")
        history = catalog.detail(doc["document_id"])["versions"]
        self.assertEqual(history[1]["cleanup"], "failed")
        self.assertNotIn("SECRET", str(history))
        r = self.client.post("/documents/" + doc["document_id"] + "/cleanup")
        self.assertEqual(r.json()["versions"][1]["cleanup"], "done")
        self.assertEqual(self.collection.count(), 1)
        self.assertEqual(self.client.post("/documents/index/" + doc["saved_filename"]).status_code, 409)

    def test_partial_write_and_retry(self):
        doc = self.publish()
        real = self.collection.upsert

        def partial(**kwargs):
            real(**{k: v[:1] for k, v in kwargs.items()})
            raise OSError("SECRET")

        with patch.object(self.collection, "upsert", side_effect=partial):
            self.update(doc, "Beta" * 300, 500)
        state = catalog.detail(doc["document_id"])
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["failure"], "DATABASE_ERROR")
        self.assertEqual(self.collection.count(), 1)
        self.assertEqual(self.top()[0]["text"], "Alpha")
        r = self.client.post("/documents/" + doc["document_id"] + "/retry")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertNotEqual(r.json()["version_id"], state["latest_version_id"])
        self.assertEqual(self.collection.count(), 3)
        self.assertEqual(self.top()[0]["version_id"], r.json()["version_id"])

    def test_silent_partial_write_detected(self):
        doc = self.publish()
        real = self.collection.upsert
        with patch.object(self.collection, "upsert", side_effect=lambda **kw: real(
                **{k: v[:1] for k, v in kw.items()})):
            self.update(doc, "B" * 1000, 500)
        self.assertEqual(self.collection.count(), 1)
        self.assertEqual(self.top()[0]["version_id"], doc["version_id"])

    def test_sqlite_switch_rollback_after_chroma_success(self):
        doc = self.publish()
        with catalog.transaction(True) as db:
            db.execute("""CREATE TRIGGER reject_switch BEFORE UPDATE OF active_version_id ON documents
                          BEGIN SELECT RAISE(ABORT, 'simulate crash'); END""")
        with patch.object(self.collection, "upsert", wraps=self.collection.upsert) as upsert:
            self.update(doc, "Beta", 500)
            upsert.assert_called_once()
        self.assertEqual(catalog.detail(doc["document_id"])["active_version_id"], doc["version_id"])
        self.assertEqual(self.top()[0]["text"], "Alpha")
        self.assertEqual(self.collection.count(), 1)
        self.assertEqual(catalog.detail(doc["document_id"])["versions"][0]["cleanup"], "done")

    def test_read_during_update_and_failure(self):
        doc = self.publish()
        entered, release = Event(), Event()

        def broken(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(15))
            raise TimeoutError("SECRET")

        self.embed.side_effect = broken
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(self.update, doc, "Beta", 504)
            try:
                self.assertTrue(entered.wait(10))
                self.assertEqual(self.top()[0]["text"], "Alpha")
                self.assertEqual(catalog.detail(doc["document_id"])["status"], "building")
                self.update(doc, "Charlie", 409)
                self.upload("unrelated")  # writes proceed while model waits
            finally:
                release.set()
            job.result()
        self.assertEqual(self.top()[0]["text"], "Alpha")
        self.assertEqual(catalog.detail(doc["document_id"])["failure"], "MODEL_TIMEOUT")
        self.assertTrue(self.index(self.upload(name="copy.txt"))["reused"])
        self.assertEqual(self.embed.call_count, 2)

    def test_delete_while_new_vectors_already_written(self):
        doc = self.publish()
        entered, release = Event(), Event()
        real = self.collection.upsert

        def pause(**kwargs):
            real(**kwargs)
            entered.set()
            self.assertTrue(release.wait(15))

        with patch.object(self.collection, "upsert", side_effect=pause), ThreadPoolExecutor(1) as pool:
            job = pool.submit(self.update, doc, "Beta", 404)
            try:
                self.assertTrue(entered.wait(10))
                self.assertEqual(self.top()[0]["text"], "Alpha")
                r = self.client.delete("/documents/" + doc["document_id"])
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(self.top(), [])
            finally:
                release.set()
            job.result()
        self.assertEqual(self.top(), [])
        self.assertEqual(self.collection.count(), 0)
        self.assertEqual(self.client.post("/documents/index/" + doc["saved_filename"]).status_code, 404)
        self.assertEqual(self.client.get("/documents/" + doc["document_id"]).status_code, 404)

    def test_delete_cleanup_failed_and_recovery(self):
        old = self.publish("A" * 1600)
        other = self.publish("Beta")
        with patch.object(self.collection, "delete", side_effect=RuntimeError("SECRET")):
            r = self.client.delete("/documents/" + old["document_id"])
            self.assertEqual(r.json()["versions"][0]["cleanup"], "failed")
        self.assertEqual(self.collection.count(), 5)
        self.assertEqual(self.top()[0]["document_id"], other["document_id"])
        lifecycle.recover()
        lifecycle.recover()
        self.assertEqual(self.collection.count(), 1)
        self.assertEqual(catalog.recovery_ids(), [])

    def test_delete_transaction_failure_preserves_old(self):
        doc = self.publish()
        with catalog.transaction(True) as db:
            db.execute("""CREATE TRIGGER reject_delete BEFORE UPDATE OF deleted_at ON documents
                          BEGIN SELECT RAISE(ABORT,'simulated'); END""")
        r = self.client.delete("/documents/" + doc["document_id"])
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.top()[0]["version_id"], doc["version_id"])

    def test_interrupted_stage_on_startup(self):
        doc = self.publish()
        config = dict(OPTIONS, model="embedding-3", dimensions=1024, strategy="recursive")
        attempt = catalog.claim(doc["document_id"], doc["version_id"], config)
        self.collection.upsert(ids=["orphan"], documents=["orphan"], embeddings=[[.0]*1024],
                               metadatas=[{"version_id": attempt["version_id"]}])
        self.assertEqual(self.top()[0]["version_id"], doc["version_id"])
        with TestClient(app):
            state = catalog.detail(doc["document_id"])
            self.assertEqual(state["failure"], "INTERRUPTED")
            self.assertEqual(self.collection.count(), 1)
        self.assertEqual(self.top()[0]["version_id"], doc["version_id"])
        self.assertEqual(self.embed.call_count, 1)

    def test_switch_during_query_retries_without_second_embedding(self):
        old = self.publish()
        other = self.publish("Beta")
        real = self.collection.query
        def query(**kwargs):
            result = real(**kwargs)
            if not catalog.detail(old["document_id"], True)["deleted_at"]:
                lifecycle.delete(old["document_id"])
            return result
        with patch.object(self.collection, "query", side_effect=query):
            self.assertEqual(self.top()[0]["document_id"], other["document_id"])
        self.query_embed.assert_called_once()

    def test_legacy_sidecar_and_shadowing(self):
        self.uploads.mkdir()
        old = self.uploads / "old.txt"
        old.write_text("Beta", encoding="utf-8")
        sidecar = self.uploads / "old.txt.meta.json"
        sidecar.write_text(json.dumps(dict(saved_filename=old.name, original_filename="manual.txt")))
        legacy = self.db.create_collection("old_index", embedding_function=None)
        legacy.upsert(ids=["old_0","other_0"], embeddings=[[.0]*1024, [.7]+[.0]*1023],
                      documents=["stale", "other"], metadatas=[dict(source=s,chunk_index=0)
                          for s in [old.name, "else.txt"]])
        with patch.object(retriever, "get_collection", return_value=legacy):
            self.assertEqual(self.top()[0]["text"], "stale")
            indexed = self.index(dict(saved_filename=old.name))
            sidecar.write_text("{}")
            self.assertEqual(self.top()[0]["original_filename"], "manual.txt")
            self.assertEqual(self.top()[0]["text"], "Beta")
            lifecycle.delete(indexed["document_id"])
            self.assertEqual(self.top()[0]["text"], "other")
        self.assertEqual(legacy.count(), 2)
        self.assertTrue(old.exists())

    def test_resource_guard_before_embedding(self):
        doc = self.upload("x"*5000)
        url = "/documents/index/" + doc["saved_filename"]
        for params in ("?chunk_size=4097", "?chunk_size=2&overlap=1"):
            self.assertEqual(self.client.post(url + params).status_code, 413)
        self.embed.assert_not_called()
        self.assertEqual(self.collection.count(), 0)
