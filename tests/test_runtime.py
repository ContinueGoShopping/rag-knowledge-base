"""Offline regression checks for configuration, timing and service isolation."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from app.core.exceptions import ConfigurationError
from app.core.model_client import close_model_client, model_client
from app.core.timing import collect, stage
from app.launcher import run
from app.services import embedding, llm, retriever, vector_store
from tests.live import fixture_root
from tests.test_document_lifecycle import LifecycleCase


class RuntimeTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, ZHIPU_API_KEY="offline",
                                    RAG_MODEL_TIMEOUT="70", RAG_MODEL_RETRIES="0"))
        close_model_client()
        self.addCleanup(close_model_client)

    def test_parallel_client_reuse_and_close(self):
        factory = Mock()
        with ThreadPoolExecutor(max_workers=12) as pool:
            clients = list(pool.map(lambda _: model_client(factory), range(30)))
        self.assertTrue(all(c is clients[0] for c in clients))
        self.assertIs(embedding.get_embedding_client(), llm.get_llm_client())
        factory.assert_called_once()
        self.assertEqual(factory.call_args.kwargs["max_retries"], 0)
        self.assertEqual(factory.call_args.kwargs["timeout"].read, 70)
        close_model_client()
        close_model_client()
        clients[0].close.assert_called_once()

    def test_every_chroma_client_closed_even_if_another_close_fails(self):
        first, second = Mock(), Mock()
        first.close.side_effect = RuntimeError
        with patch.object(vector_store, "_clients", {"first": first, "second": second}):
            with self.assertRaises(RuntimeError):
                vector_store.close_clients()
            first.close.assert_called_once()
            second.close.assert_called_once()
            self.assertEqual(vector_store._clients, {})

    def test_invalid_config_does_not_construct_sdk(self):
        factory = Mock()
        for params in (dict(ZHIPU_API_KEY=" "), dict(RAG_MODEL_TIMEOUT="nan"), dict(RAG_MODEL_RETRIES="-1")):
            with patch.dict(os.environ, params), self.assertRaises(ConfigurationError):
                model_client(factory)
        factory.assert_not_called()

    def test_timings_isolated_even_on_error(self):
        with collect() as outer:
            with collect() as nested, self.assertRaises(RuntimeError), stage("failure"):
                raise RuntimeError
            self.assertIn("failure", nested)
            self.assertEqual(outer, {})

    def test_business_tree_rejected_as_fixture(self):
        with TemporaryDirectory() as t:
            root = Path(t).resolve()
            for invalid in (root, root/"business", root/"business"/"uploads"):
                with self.assertRaises(ValueError):
                    fixture_root(invalid, root/"business")
            (root/"isolated").mkdir()
            self.assertEqual(fixture_root(root/"isolated", root/"business"), root/"isolated")

    def test_existing_and_incompatible_ports_never_spawn(self):
        with patch("app.launcher.occupied", return_value=True), patch("app.launcher.same_ui", return_value=True), \
                patch("app.launcher.mp.get_context") as spawn, \
                patch("app.launcher.ready", return_value=True) as ready:
            run(8010, 8510, True)
            ready.return_value = False
            with self.assertRaisesRegex(RuntimeError, "8010"):
                run(8010, 8510, True)
            with self.assertRaisesRegex(RuntimeError, "different"):
                run(8010, 8010, True)
            spawn.assert_not_called()


class RuntimeApiTests(LifecycleCase):
    def test_missing_configuration_and_invalid_threshold(self):
        self.publish("Alpha")
        with patch.dict(os.environ, ZHIPU_API_KEY="", ZHIPU_CHAT_MODEL=""):
            response = self.client.post("/console/ask", json={"question":"Alpha","strategy":"bm25"})
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["code"], "CONFIGURATION_ERROR")
        with patch.dict(os.environ, RAG_MAX_DISTANCE="nan"):
            response = self.client.post("/rag/ask", json={"question":"Alpha"})
            self.assertEqual(response.status_code, 503)
        self.query_embed.assert_not_called()

    def test_shared_qa_logic_and_scoped_timing(self):
        self.publish("Alpha")
        body = dict(question="Alpha", strategy="hybrid", rerank=True, rejection={"rerank_min_score":-2.5})
        scorer = Mock()
        scorer.predict.return_value = [(1., 5, 5)]
        answer = dict(answer="根据[资料1]", model="offline", usage=None)
        with patch.object(retriever.reranker, "_loader", return_value=scorer) as loader, \
                patch("app.services.rag_service.generate_answer", return_value=answer), \
                patch.object(retriever, "_build_bm25", wraps=retriever._build_bm25) as build, \
                self.assertLogs("rag", level="INFO") as logs:
            api = self.client.post("/rag/ask", json=body).json()
            ui = self.client.post("/console/ask", json=body).json()
        self.assertEqual(api["answer"], ui["answer"])
        self.assertEqual(api["rejection"], ui["rejection"])
        self.assertEqual(ui["cited_ids"], [s["reference_id"] for s in api["cited_sources"]])
        self.assertEqual(ui["retrieved_sources"][0]["text"], "Alpha")
        self.assertNotIn("text", api["retrieved_sources"][0])
        self.assertGreaterEqual(ui["timings"]["search"], 0)
        self.assertIn("rerank", ui["timings"])
        self.assertEqual(self.query_embed.call_count, 2)
        loader.assert_called_once()
        build.assert_called_once()
        output = " ".join(logs.output)
        for field in ("sqlite", "chroma", "bm25_build", "rerank_load", "rerank_inference"):
            self.assertIn(field, output)
        self.assertNotIn("Alpha", output)

    def test_short_filtered_ann_recovers_only_active_versions(self):
        old = self.publish("A" * 1600)
        active = self.publish("Beta")
        empty = {key: [[]] for key in ("ids", "documents", "metadatas", "distances")}
        with patch.object(self.collection, "delete", side_effect=RuntimeError):
            self.client.delete("/documents/" + old["document_id"])
        with patch.object(self.collection, "query", return_value=empty):
            result = self.top()
            self.assertEqual([r["document_id"] for r in result], [active["document_id"]])
            self.assertEqual(result[0]["distance"], .25)
            self.query_embed.assert_called_once()
            self.assertEqual(retriever.retrieve_chunks("A", top_k=1, max_distance=.2), [])

    def test_missing_active_storage_is_an_error_not_knowledge_rejection(self):
        active = self.publish("Alpha")
        self.collection.delete(where={"version_id": active["version_id"]})
        with patch("app.services.rag_service.generate_answer", side_effect=AssertionError):
            result = self.client.post("/console/ask", json={"question": "Alpha"})
        self.assertEqual(result.status_code, 500)
        self.assertEqual(result.json()["code"], "DATABASE_ERROR")
        self.query_embed.assert_not_called()
