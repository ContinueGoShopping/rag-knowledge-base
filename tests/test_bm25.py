import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from app.services import document_lifecycle, embedding, retriever
from app.services.bm25 import BM25Index, tokenize
from app.services.vector_store import VectorIndex
from evaluation.bm25 import compare
from evaluation.metrics import Candidate, score_case
from tests.test_document_lifecycle import LifecycleCase


class KeywordTests(unittest.TestCase):
    def test_union_merges_evidence_not_duplicate_chunks_or_hits(self):
        case = dict(id="q", answerable=True, evidence=[
            dict(doc_id="doc", start=1, end=3), dict(doc_id="doc", start=8, end=10)])
        def score(spans):
            candidates = [Candidate("doc", a, b, 1, str(i)) for i, (a, b) in enumerate(spans)]
            return dict(score_case(case, candidates, 3, lambda _: True), latency_ms=0)
        dense = score([(0, 4), (1, 5)])
        keywords = score([(5, 7), (8, 12)])
        result = compare([(dense, keywords)])
        self.assertEqual(result["vector"]["recall_at_k"], .5)
        self.assertEqual(result["bm25"]["hit_at_1"], 0)
        self.assertEqual(result["bm25"]["mrr_at_k"], .5)
        self.assertEqual(result["union_up_to_six"]["macro_recall"], 1)
        self.assertEqual(result["union_up_to_six"]["covered"], 2)
        self.assertEqual(compare([(dense, dense)])["union_up_to_six"]["covered"], 1)

    def test_mixed_text_and_identifiers(self):
        words = tokenize("报销 HR-LV-21，FIN-EX-07B、Ｅ７０１/Server 007 7.50！")
        self.assertEqual(words, ["报销", "hr-lv-21", "fin-ex-07b", "e701", "server", "007", "7.50"])
        self.assertEqual(tokenize("hr‑lv‑21"), ["hr-lv-21"])
        self.assertIn("发票", tokenize("申请电子发票"))

    def test_identifiers_do_not_match_fragments(self):
        index = BM25Index([dict(id="a", text="HR-LV-21 FIN-EX-07B E701"),
                           dict(id="b", text="HR-LV-210 FIN-EX-07 E7011")])
        for term in ("HR-LV-21", "fin-ex-07b", "e701"):
            self.assertEqual([h["chunk_id"] for h in index.search(term)], ["a"])
        for term in ("HR", "E70", "07B", "123", "", " \t ", "！？😊", "的 了"):
            self.assertEqual(index.search(term), [])
        self.assertEqual(BM25Index([]).search("query"), [])
        self.assertEqual(BM25Index([dict(id="x", text="!!")]).search("query"), [])
        with self.assertRaises(ValueError):
            index.search("e701", 0)

    def test_hand_calculated_scores_ties_and_repeated_terms(self):
        chunks = [dict(id="z", text="API B"), dict(id="b", text="API B"), dict(id="x", text="API API")]
        expected = math.log1p(.5 / 3.5)
        for docs in (chunks, chunks[::-1]):
            index = BM25Index(docs)
            hits = index.search("Api API")
            self.assertEqual(hits, index.search("api"))
            self.assertEqual([h["chunk_id"] for h in hits], ["x", "b", "z"])
            self.assertEqual([h["rank"] for h in hits], [1, 2, 3])
            self.assertAlmostEqual(hits[0]["raw_score"], expected * 5 / 3.5)
            self.assertAlmostEqual(hits[1]["raw_score"], expected)
            self.assertEqual(index.search("Api", 2), hits[:2])
        short, long = BM25Index([dict(id="a", text="api"), dict(id="b", text="api b c")]).search("api")
        self.assertGreater(short["raw_score"], long["raw_score"])


class KeywordLifecycleTests(LifecycleCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(retriever, "keywords", retriever.KeywordCache()))

    def keywords(self, question):
        return retriever.search(question, strategy="bm25")

    def test_shared_search_api_and_no_model(self):
        self.publish("HR-LV-21 报销")
        with patch("app.services.rag_service.generate_answer", side_effect=AssertionError):
            for q in ("", "  ", "？？", "HR-LV-22"):
                r = self.client.post("/rag/search", json=dict(question=q, strategy="bm25"))
                self.assertEqual(r.json(), [])
            request = dict(question="hr-lv-21", top_k=1)
            bm, = self.client.post("/rag/search", json=dict(request, strategy="bm25")).json()
            self.query_embed.assert_not_called()
            dense, = self.client.post("/rag/search", json=request).json()
            self.assertEqual((bm["retriever"], dense["retriever"]), ("bm25", "vector"))
            for k in ("chunk_id", "rank", "document_id", "version_id", "text", "source", "start_page", "end_page"):
                self.assertEqual(bm[k], dense[k])
            self.assertGreater(bm["raw_score"], 0)
            self.assertEqual(dense["raw_score"], 0)
            self.assertEqual(self.client.post("/rag/search", json={"question": " "}).status_code, 422)

    def test_reuse_rebuild_cleanup_and_restart(self):
        self.assertEqual(self.keywords("alpha"), [])
        doc = self.publish()
        with patch.object(retriever, "_build_bm25", wraps=retriever._build_bm25) as build:
            with ThreadPoolExecutor(4) as pool:
                hits = list(pool.map(self.keywords, ["Alpha"] * 6))
            self.assertTrue(all(r[0]["version_id"] == doc["version_id"] for r in hits))
            build.assert_called_once()
            with patch.object(VectorIndex, "remove", side_effect=OSError):
                new = self.update(doc, "Beta")
                self.assertEqual(self.keywords("alpha"), [])
                self.assertEqual(self.keywords("beta")[0]["version_id"], new["version_id"])
                self.assertEqual(build.call_count, 2)
                self.assertEqual(retriever.KeywordCache().search("beta", 3), self.keywords("beta"))
                document_lifecycle.delete(doc["document_id"])
                self.assertEqual(self.keywords("beta"), [])
                self.assertEqual(self.collection.count(), 2)

    def test_failed_refresh_does_not_serve_stale_and_retries(self):
        doc = self.publish()
        self.assertTrue(self.keywords("alpha"))
        with patch.object(self.collection, "upsert", side_effect=OSError):
            self.update(doc, "Beta", 500)
        self.assertTrue(self.keywords("alpha"))
        self.update(doc, "Charlie")
        with patch.object(self.collection, "get", return_value={"ids": [], "documents": [], "metadatas": []}):
            r = self.client.post("/rag/search", json=dict(question="Alpha", strategy="bm25"))
            self.assertEqual(r.status_code, 503)
            self.assertEqual(r.json()["code"], "BM25_UNAVAILABLE")
        self.assertEqual(self.keywords("alpha"), [])
        self.assertTrue(self.keywords("charlie"))

    def test_switch_during_build_and_delete_during_query(self):
        doc = self.publish()
        built, release = Event(), Event()
        original = retriever._build_bm25

        def slow(snapshot):
            index = original(snapshot)
            built.set()
            self.assertTrue(release.wait(10))
            return index

        with patch.object(retriever, "_build_bm25", side_effect=slow), ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.keywords, "Alpha")
            try:
                self.assertTrue(built.wait(10))
                self.update(doc, "Beta")
            finally:
                release.set()
            self.assertEqual(future.result(), [])
        index = retriever.keywords._index
        def drop(terms, k):
            hits = BM25Index.search_terms(index, terms, k)
            document_lifecycle.delete(doc["document_id"])
            return hits
        with patch.object(index, "search_terms", side_effect=drop):
            self.assertEqual(self.keywords("beta"), [])

    def test_legacy_case_variants_hidden_before_top_k(self):
        self.uploads.mkdir()
        path = self.uploads / "old.txt"
        path.write_bytes(b"Beta")
        legacy = self.db.create_collection("archive", embedding_function=None)
        legacy.upsert(ids=["stale", "valid"], embeddings=[[.0]*1024, [.6]+[.0]*1023],
                      documents=["stale", "allowed"],
                      metadatas=[dict(source="OLD.TXT", chunk_index=0), dict(source="other.txt", chunk_index=0)])
        with patch.object(retriever, "get_collection", return_value=legacy):
            self.assertTrue(self.keywords("stale"))
            doc = self.index(dict(saved_filename=path.name))
            self.update(doc, "Current")
            self.assertEqual(self.top()[0]["text"], "Current")
            self.assertEqual(self.keywords("stale"), [])
            document_lifecycle.delete(doc["document_id"])
            self.assertEqual(self.top()[0]["text"], "allowed")
            self.assertEqual(self.keywords("stale"), [])
            self.assertTrue(self.keywords("allowed"))
            self.assertEqual(legacy.count(), 2)

    def test_distances_isolated_even_with_equal_dimensions(self):
        doc = self.publish("Alpha")
        with patch.object(embedding, "EMBEDDING_MODEL", "other"):
            other = self.publish("Beta")
            self.assertEqual(self.top()[0]["document_id"], other["document_id"])
            self.query_embed.assert_called_once()
            self.assertEqual(self.query_embed.call_args.kwargs["model"], "other")
        self.assertEqual(self.top()[0]["document_id"], doc["document_id"])
        self.assertEqual(self.query_embed.call_count, 2)
        self.assertEqual(len(self.keywords("Alpha Beta")), 2)
