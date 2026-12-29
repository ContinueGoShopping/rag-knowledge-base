import os
import unittest
from unittest.mock import patch

from app.core.exceptions import ServiceError
from app.services import document_lifecycle, retriever
from app.services.rrf import fuse
from app.services.vector_store import VectorIndex
from evaluation.rrf import changes, metrics, replay
from evaluation.metrics import Candidate, score_case
from tests.test_document_lifecycle import LifecycleCase


def hit(cid, raw=0.5, version="v"):
    return dict(chunk_id=cid, version_id=version, document_id="doc", raw_score=raw, text="same")


class FusionTests(unittest.TestCase):
    def test_hand_calculation_and_provenance(self):
        dense = [hit("x", .1), hit("y", .8)]
        bm = [hit("y", 7), hit("z", 100)]
        joint, x, z = fuse(dense, bm)
        self.assertEqual([joint["chunk_id"], x["chunk_id"], z["chunk_id"]], ["y", "x", "z"])
        self.assertEqual(joint["routes"], {"dense": {"rank": 2, "raw_score": .8},
                                           "bm25": {"rank": 1, "raw_score": 7}})
        self.assertAlmostEqual(joint["rrf_score"], 1/62 + 1/61)
        self.assertAlmostEqual(x["raw_score"], 1/61)
        self.assertAlmostEqual(z["rrf_score"], 1/62)
        self.assertEqual(joint["rank"], 1)
        self.assertNotIn("routes", dense[0])
        first, = fuse(dense, bm, k=10, top_k=1)
        self.assertAlmostEqual(first["rrf_score"], 1/11 + 1/12)

    def test_same_route_duplicates_leave_original_positions(self):
        left = [hit("a"), hit("a"), hit("b")]
        a, b = fuse(left, [hit("a"), hit("a")])
        self.assertAlmostEqual(a["rrf_score"], 2/61)
        self.assertEqual(b["routes"]["dense"]["rank"], 3)
        self.assertAlmostEqual(b["rrf_score"], 1/63)
        best, = fuse([dict(hit("x"), rank=4), dict(hit("x"), rank=2)], [])
        self.assertAlmostEqual(best["rrf_score"], 1/62)

    def test_stable_ties_identity_and_empty_inputs(self):
        self.assertEqual(fuse([], []), [])
        self.assertEqual(fuse([], [hit("only")])[0]["rank"], 1)
        self.assertEqual(fuse([hit("only")], [])[0]["rank"], 1)
        for left, right in (([hit("z"), hit("a")], [hit("a"), hit("z")]),
                            ([hit("a"), hit("z")], [hit("z"), hit("a")])):
            self.assertEqual([c["chunk_id"] for c in fuse(left, right)], ["a", "z"])
        self.assertEqual(len(fuse([hit("x")], [hit("x", version="other")])), 2)
        for invalid in (True, 0, -1, 2.5):
            with self.assertRaises(ValueError):
                fuse([], [], k=invalid)

    def test_eval_excludes_displaced_evidence_and_tracks_losses(self):
        case = dict(id="sample", answerable=True, evidence=[
            dict(doc_id="d", start=1, end=2), dict(doc_id="d", start=3, end=4)])
        def row(ids):
            return score_case(case, [Candidate("d", i, i+1, .5, str(i)) for i in ids], 3, lambda _: True)
        dense, bm = row([7, 8, 3]), row([8, 7, 5])
        result = replay(case, dense, bm, 60)
        self.assertEqual(len(result["full_ranking"]), 4)
        self.assertEqual(metrics([result])["multi_rate"], 0)
        self.assertEqual(result["recall"], .5)
        self.assertEqual(changes([dense], [result])["lost_hit"], [])
        other = replay(case, row([7, 8, 3]), row([8, 7, 0]), 60)
        self.assertEqual(changes([dense], [other])["lost_hit"], ["sample"])
        self.assertEqual(other["recall"], 0)


class HybridTests(LifecycleCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(retriever, "keywords", retriever.KeywordCache()))
        self.chat = self.enterContext(patch("app.services.rag_service.generate_answer",
                                          return_value=dict(answer="结果[资料1]", model="mock", usage=None)))

    def request(self, endpoint="search", **kwargs):
        body = dict(question="Alpha", strategy="hybrid")
        return self.client.post("/rag/" + endpoint, json={**body, **kwargs})

    def test_depths_and_raw_recall_before_gate(self):
        self.publish()
        self.publish("Alpha Beta")
        self.query_embed.side_effect = lambda texts, **kw: [[1.] + [0.] * 1023]
        for strategy in ("dense", "vector"):
            self.assertFalse(self.request("ask", strategy=strategy).json()["llm_called"])
            self.assertEqual(self.request(strategy=strategy).json()[0]["raw_score"], 1)
        with patch.object(self.collection, "query", wraps=self.collection.query) as query, \
             patch.object(retriever.keywords, "search", wraps=retriever.keywords.search) as keywords:
            r = self.request(dense_k=1, bm25_k=8, rrf_k=10, top_k=1)
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(query.call_args.kwargs["n_results"], 1)
            keywords.assert_called_once_with("Alpha", 8)
            first, = r.json()
            self.assertEqual(first["routes"]["dense"]["raw_score"], 1)
            self.assertAlmostEqual(first["rrf_score"], 1/11 + 1/(10 + first["routes"]["bm25"]["rank"]))
        with patch.dict(os.environ, RAG_MAX_DISTANCE="0"):
            for strategy in ("hybrid", "bm25"):
                answer = self.request("ask", strategy=strategy).json()
                self.assertTrue(answer["llm_called"])
                source = answer["cited_sources"][0]
                self.assertEqual(source, answer["retrieved_sources"][0])
                self.assertEqual(source["retriever"], strategy)
                self.assertEqual(source["rank"], source["reference_id"])
                if strategy == "bm25":
                    self.assertIsNone(source["distance"])
                else:
                    self.assertEqual(source["distance"], 1)
                    self.assertEqual(source["routes"]["dense"]["raw_score"], 1)
                    self.assertEqual(source["raw_score"], source["rrf_score"])

    def test_single_route_failures_and_double_failure(self):
        doc = self.publish()
        self.query_embed.side_effect = TimeoutError("SECRET")
        fallback, = self.request().json()
        self.assertEqual(fallback["failed_routes"], ["dense"])
        self.assertEqual(list(fallback["routes"]), ["bm25"])
        self.assertEqual(fallback["version_id"], doc["version_id"])
        with patch.object(retriever.keywords, "search", side_effect=ServiceError("BM25_UNAVAILABLE")):
            both = self.request("ask")
            self.assertEqual(both.status_code, 503, both.text)
            self.assertNotIn("SECRET", both.text)
            self.chat.assert_not_called()
            self.query_embed.side_effect = None
            self.query_embed.return_value = [[0.] * 1024]
            source = self.request("ask").json()["cited_sources"][0]
            self.assertEqual(source["failed_routes"], ["bm25"])
            self.assertEqual(list(source["routes"]), ["dense"])

    def test_error_and_empty_route_is_not_knowledge_refusal(self):
        for dense, keyword in ((TimeoutError(), []), ([], RuntimeError())):
            with patch.object(retriever, "_dense", side_effect=[dense, dense]), \
                 patch.object(retriever.keywords, "search", side_effect=[keyword, keyword]):
                for endpoint in ("ask", "search"):
                    response = self.request(endpoint)
                    self.assertEqual(response.status_code, 503, response.text)
                    self.assertIn("RETRIEVAL_UNAVAILABLE", response.text)
        self.chat.assert_not_called()

    def test_empty_and_validation(self):
        self.assertEqual(self.request().json(), [])
        self.assertFalse(self.request("ask").json()["llm_called"])
        self.chat.assert_not_called()
        for endpoint in ("ask", "search"):
            for bad in (dict(dense_k=0), dict(bm25_k=101), dict(rrf_k=-1), dict(rrf_k=True),
                        dict(strategy="other"), dict(question="  ")):
                self.assertEqual(self.request(endpoint, **bad).status_code, 422)
        self.query_embed.assert_not_called()

    def test_deleted_and_stale_vectors_excluded_from_both_routes(self):
        doc = self.publish("Alpha old")
        self.assertTrue(self.request().json())
        with patch.object(VectorIndex, "remove", side_effect=OSError):
            new = self.update(doc, "Alpha latest")
            hit, = self.request().json()
            self.assertEqual(hit["version_id"], new["version_id"])
            self.assertEqual(set(hit["routes"]), {"dense", "bm25"})
            document_lifecycle.delete(doc["document_id"])
            self.assertEqual(self.request().json(), [])
            self.assertEqual(self.collection.count(), 2)

    def test_switch_between_routes_and_during_generation(self):
        doc = self.publish()
        real = retriever.keywords.search
        def switch(*args):
            self.update(doc, "Alpha new")
            return real(*args)
        with patch.object(retriever.keywords, "search", side_effect=switch):
            self.assertEqual(self.request("ask").status_code, 409)
            self.chat.assert_not_called()
        def delete(messages):
            document_lifecycle.delete(doc["document_id"])
            return dict(answer="obsolete", model="mock", usage=None)
        self.chat.side_effect = delete
        response = self.request("ask")
        self.assertEqual(response.status_code, 409)
        self.assertNotIn("obsolete", response.text)

    def test_version_conflict_is_not_degraded(self):
        self.publish()
        with patch.object(retriever.keywords, "search", side_effect=ServiceError("VERSION_CONFLICT")):
            self.assertEqual(self.request("ask").status_code, 409)
            self.chat.assert_not_called()
