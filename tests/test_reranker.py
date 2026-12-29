"""No model download or real inference in the unit and API regression suite."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from app.services import document_lifecycle, retriever
from app.services.reranker import Reranker
from tests.test_document_lifecycle import LifecycleCase


def candidates(n=5):
    return [dict(rank=i, text=str(i), chunk_id=f"v_{i}", document_id="doc", version_id="v",
                 start_page=2, end_page=3, source="x.pdf", chunk_index=i-1, raw_score=1/i,
                 routes={"dense": {"rank": i, "raw_score": .1}}, rrf_score=1/i)
            for i in range(1, n+1)]


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.predict.side_effect = lambda q, texts: [(float(t), 601, 512) for t in texts]
        self.loader = Mock(return_value=self.model)
        self.service = Reranker(batch_size=2, loader=self.loader)

    def test_empty_single_and_concurrent_reuse(self):
        self.assertEqual(self.service.rerank("q", []), [])
        self.loader.assert_not_called()
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: self.service.rerank("q", candidates(1)), range(6)))
        self.loader.assert_called_once()
        self.assertEqual(self.model.predict.call_count, 6)
        self.assertTrue(all(r[0]["rank"] == r[0]["pre_rerank_rank"] == 1 for r in results))

    def test_batches_metadata_and_truncation(self):
        original = candidates()
        ranked = self.service.rerank("q", original)
        self.assertEqual([len(c.args[1]) for c in self.model.predict.call_args_list], [2, 2, 1])
        self.assertEqual([c["pre_rerank_rank"] for c in ranked], [5, 4, 3])
        self.assertEqual([c["rank"] for c in ranked], [1, 2, 3])
        self.assertTrue(all(c["rerank_truncated"] for c in ranked))
        self.assertEqual(ranked[0]["rerank_original_tokens"], 601)
        self.assertEqual(ranked[0]["rerank_tokens"], 512)
        for key in original[-1].keys() - {"rank"}:
            self.assertEqual(ranked[0][key], original[-1][key])
        self.assertEqual(original, candidates())

    def test_equal_logits_preserve_input_rank(self):
        self.model.predict.side_effect = lambda q, texts: [(-2., 10, 10)] * len(texts)
        result = self.service.rerank("q", candidates())
        self.assertEqual([c["pre_rerank_rank"] for c in result], [1, 2, 3])
        self.assertFalse(result[0]["rerank_truncated"])

    def test_load_failure_retry_and_invalid_outputs(self):
        self.loader.side_effect = [OSError("SECRET"), self.model]
        failed = self.service.rerank("q", candidates())
        self.assertEqual(failed[0]["rerank_reason"], "load_failed")
        self.assertNotIn("SECRET", str(failed))
        self.assertEqual(self.service.rerank("q", candidates())[0]["rerank_status"], "ok")
        for bad in ([], [(float("nan"), 1, 1)], [(1, 2, 3)]):
            self.model.predict.side_effect = None
            self.model.predict.return_value = bad
            self.assertEqual(self.service.rerank("q", candidates(1))[0]["rerank_reason"], "inference_failed")

    def test_partial_failure_discards_all_logits(self):
        self.model.predict.side_effect = [[(-4, 1, 1), (10, 1, 1)], RuntimeError("SECRET")]
        with self.assertLogs("rag", "WARNING") as log:
            out = self.service.rerank("q", candidates())
        self.assertNotIn("SECRET", str(log.output))
        self.assertEqual([c["pre_rerank_rank"] for c in out], [1, 2, 3])
        for c in out:
            self.assertNotIn("rerank_score", c)
            self.assertEqual(c["rerank_status"], "fallback")
            self.assertEqual(c["rerank_reason"], "inference_failed")


class RerankApiTests(LifecycleCase):
    def setUp(self):
        super().setUp()
        self.model = Mock()
        self.model.predict.side_effect = lambda q, texts: [(i, 14, 14) for i in range(len(texts))]
        self.loader = Mock(return_value=self.model)
        self.enterContext(patch.object(retriever, "reranker", Reranker(loader=self.loader)))
        self.enterContext(patch.object(retriever, "keywords", retriever.KeywordCache()))
        self.chat = self.enterContext(patch("app.services.rag_service.generate_answer",
                                          return_value=dict(answer="结果[资料1]", model="mock", usage=None)))

    def request(self, route="search", **kw):
        body = dict(strategy="hybrid", question="Alpha", rerank=True)
        return self.client.post("/rag/" + route, json={**body, **kw})

    def test_default_off_pool_and_citation(self):
        for i in range(5):
            self.publish(f"Alpha {i}")
        original = self.request(rerank=False, top_k=5).json()
        self.assertNotIn("rerank_status", original[0])
        self.loader.assert_not_called()
        with patch.object(retriever.keywords, "search", wraps=retriever.keywords.search) as bm, \
             patch.object(self.collection, "query", wraps=self.collection.query) as query:
            result = self.request().json()
            bm.assert_called_once_with("Alpha", 5)
            self.assertEqual(query.call_args.kwargs["n_results"], 5)
        self.assertEqual(len(result), 3)
        self.assertEqual([c["chunk_id"] for c in result], [c["chunk_id"] for c in original[::-1][:3]])
        answer = self.request("ask").json()
        source = answer["cited_sources"][0]
        self.assertEqual(source, answer["retrieved_sources"][0])
        self.assertEqual((source["pre_rerank_rank"], source["rank"], source["reference_id"]), (5, 1, 1))
        for key in ("chunk_id", "document_id", "version_id", "source", "routes", "rrf_score", "rerank_score"):
            self.assertEqual(source[key], result[0][key])
        self.assertIn(result[0]["text"], self.chat.call_args.args[0][1]["content"])
        self.loader.assert_called_once()

    def test_fallback_and_request_validation(self):
        self.publish("Alpha")
        self.loader.side_effect = FileNotFoundError("SECRET")
        for path in ("search", "ask"):
            for kwargs in (dict(rerank_pool=2), dict(rerank_pool=21), dict(rerank="yes")):
                self.assertEqual(self.request(path, **kwargs).status_code, 422)
            r = self.request(path)
            self.assertEqual(r.status_code, 200, r.text)
            c = r.json()[0] if path == "search" else r.json()["cited_sources"][0]
            self.assertEqual(c["rerank_status"], "fallback")
            self.assertEqual(c["rerank_reason"], "load_failed")
            self.assertNotIn("SECRET", r.text)

    def test_no_stale_reference_after_inference(self):
        doc = self.publish("Alpha")
        def delete(question, texts):
            document_lifecycle.delete(doc["document_id"])
            return [(1, 2, 2)]
        self.model.predict.side_effect = delete
        self.assertEqual(self.request("ask").status_code, 409)
        self.chat.assert_not_called()

    def test_bm25_only_and_dense_threshold(self):
        self.publish("Alpha")
        self.assertEqual(self.request("ask", strategy="bm25").json()["cited_sources"][0]["rerank_status"], "ok")
        self.query_embed.assert_not_called()
        self.query_embed.side_effect = lambda texts, **kw: [[1.] + [0.] * 1023]
        self.assertFalse(self.request("ask", strategy="dense").json()["llm_called"])
        self.model.predict.assert_called_once()
