"""Offline pre-generation decisions, calibration counts and endpoint regressions."""
import unittest
from unittest.mock import Mock, patch

from app.services import retriever
from app.services.rejection import decide, policy_for
from app.services.reranker import Reranker
from evaluation.rejection import decision, select, summarize, validate_reranked
from tests.test_api import ApiCase
from tests.test_document_lifecycle import LifecycleCase


class DecisionTests(unittest.TestCase):
    def test_replay_rejects_inconsistent_logits_and_provenance(self):
        original = dict(chunk_id="x", doc_id="doc", start=0, end=50, rank=1)
        ranked = dict(original, score=-2.5, rerank_score=-2.5, pre_rerank_rank=1, rerank_status="ok")
        validate_reranked([original], [ranked])
        for change in (dict(score=0), dict(end=60), dict(rerank_status="fallback"),
                       dict(pre_rerank_rank=2), dict(rerank_score=None), dict(chunk_id="other")):
            with self.assertRaises(ValueError):
                validate_reranked([original], [dict(ranked, **change)])

    def test_distance_boundaries_and_off(self):
        hits = [{"distance": d} for d in (.45, .48, .48001)]
        self.assertEqual(decide(hits, "dense_distance", .48)[0], hits[:2])
        self.assertEqual(decide(hits, *policy_for("dense", False, {"enabled": False}))[0], hits)
        self.assertEqual(decide([], "empty_only")[1]["reason"], "no_candidates")
        for value in (-1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                decide(hits, "dense_distance", value)

    def test_rerank_question_threshold_preserves_lower_scored_evidence(self):
        hits = [dict(rerank_status="ok", rerank_score=s) for s in (-2.5, -4, -7)]
        self.assertEqual(decide(hits, "rerank_logit", -2.5)[0], hits)
        self.assertEqual(decide(hits, "rerank_logit", -2.499)[0], [])
        for value in (None, float("nan")):
            row = dict(rerank_status="ok", raw_score=2., rerank_score=value)
            self.assertEqual(decide([row], "rerank_logit", -2.5)[1]["reason"], "score_unavailable")

    def test_metrics_for_false_rejection_partial_evidence_and_insufficiency(self):
        def example(group, score, matches):
            case = dict(group=group, id="case", answerable=group == "answerable",
                        evidence=[{}, {}] if group == "answerable" else [],
                        candidates={"dense": [dict(chunk_id="a", distance=score, evidence_indices=matches)]})
            return decision(case, "dense", "dense_distance", .5)
        result = summarize([example("answerable", .51, [0, 1]), example("answerable", .5, [0]),
                            example("answerable", .4, [0, 1]), example("insufficient", .3, []),
                            example("unrelated", .9, [])])
        self.assertEqual(result["estimated_chat_calls"], 3)
        self.assertEqual(result["false_rejection"]["rate"], 1/3)
        self.assertEqual(result["insufficient"]["rate"], 0)
        self.assertEqual(result["unrelated"]["rate"], 1)
        self.assertEqual(result["correct_rejection"]["rate"], .5)
        self.assertEqual(result["incomplete_passed_answerable"]["rate"], .5)
        self.assertEqual(result["incomplete_all_passed"]["rate"], 2/3)

    def test_calibration_limits_false_rejections_before_rewarding_more_rejections(self):
        table = [dict(threshold=d, false_rejection=dict(rate=f/57, count=f), correct_rejection=dict(count=n))
                 for d, f, n in [(.4, 3, 12), (.45, 2, 8), (.5, 1, 8), (.51, 1, 8), (.6, 0, 7)]]
        self.assertEqual(select(table, "dense_distance")["threshold"], .51)
        self.assertEqual(select(table, "dense_distance", 0)["threshold"], .6)


class RejectionApiTests(ApiCase):
    def setUp(self):
        super().setUp()
        self.chat = self.enterContext(patch("app.services.rag_service.generate_answer",
                                          return_value=dict(answer="[资料1]", model="mock", usage=None)))
        self.retrieve = self.enterContext(patch("app.services.rag_service.retrieve_chunks"))
        self.search = self.enterContext(patch("app.services.rag_service.search"))

    def ask(self, **options):
        return self.client.post("/rag/ask", json=dict(question="示例问题", **options))

    def test_default_distance_no_candidates_and_disabled(self):
        self.retrieve.return_value = []
        empty = self.ask(rejection={"enabled": False}).json()
        self.assertEqual(empty["rejection"]["reason"], "no_candidates")
        self.retrieve.return_value = [dict(source="a", chunk_index=1, text="x", distance=.7)]
        denied = self.ask().json()
        self.assertEqual(denied["rejection"]["reason"], "distance_above_limit")
        self.assertEqual(denied["rejection"]["best_score"], .7)
        self.assertFalse(denied["llm_called"])
        self.chat.assert_not_called()
        self.assertTrue(self.ask(rejection={"enabled": False}).json()["llm_called"])
        self.chat.assert_called_once()

    def test_distance_override_preserves_original_citation_mapping(self):
        self.retrieve.return_value = [dict(source="a", chunk_index=i, text=f"block {i}", distance=d)
                                      for i, d in enumerate((.48,.55))]
        out = self.ask(rejection=dict(dense_max_distance=.48)).json()
        self.assertEqual(out["retrieved_sources"], out["cited_sources"])
        self.assertEqual(out["cited_sources"][0]["chunk_index"], 0)
        self.assertEqual(out["rejection"]["retained"], 1)
        self.assertNotIn("block 1", str(self.chat.call_args))

    def test_reject_before_prompt_and_model(self):
        self.search.return_value = [dict(rerank_status="ok", rerank_score=-3.1, raw_score=.032)]
        with patch("app.services.rag_service.build_messages", side_effect=AssertionError):
            result = self.ask(strategy="hybrid", rerank=True, rejection=dict(rerank_min_score=-2.5))
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["rejection"]["reason"], "rerank_below_limit")
        self.assertEqual(result.json()["retrieved_sources"], [])
        self.chat.assert_not_called()

    def test_invalid_score_and_partial_outage_remain_diagnosable(self):
        for hit, reason in [({}, "score_unavailable"),
                            (dict(rerank_score=-5, failed_routes=["dense"]), "rerank_below_limit")]:
            self.search.return_value = [dict(rerank_status="ok", **hit)]
            out = self.ask(strategy="hybrid", rerank=True, rejection=dict(rerank_min_score=-2.5)).json()
            self.assertEqual(out["rejection"]["reason"], reason)
            self.assertEqual(out["rejection"].get("failed_routes"), hit.get("failed_routes"))
            self.assertIn("服务", out["answer"])
        self.chat.assert_not_called()

    def test_thresholds_cannot_cross_score_spaces(self):
        for body in [dict(strategy="hybrid", rejection=dict(dense_max_distance=.65)),
                     dict(strategy="bm25", rejection=dict(rerank_min_score=0)),
                     dict(strategy="hybrid", rejection=dict(rerank_min_score=-2.5)),
                     dict(rejection=dict(enabled="false")), dict(rejection=dict(dense_max_distance=-.5))]:
            self.assertEqual(self.ask(**body).status_code, 422)
        self.assertEqual(self.client.post("/rag/search", json=dict(question="x", rejection={})).status_code, 422)
        self.search.assert_not_called()
        self.retrieve.assert_not_called()
        self.chat.assert_not_called()

    def test_bm25_only_compares_keyword_score(self):
        self.search.return_value = [dict(source="a", chunk_index=1, text="x", raw_score=4.5)]
        self.assertFalse(self.ask(strategy="bm25", rejection=dict(bm25_min_score=5)).json()["llm_called"])
        self.assertTrue(self.ask(strategy="bm25", rejection=dict(bm25_min_score=4.5)).json()["llm_called"])
        self.chat.assert_called_once()


class RejectionFallbackTests(LifecycleCase):
    def test_model_failure_blocks_opt_in_gate_but_keeps_legacy_fallback(self):
        self.publish("Alpha")
        model = Mock()
        model.predict.side_effect = RuntimeError("SECRET")
        body = dict(question="Alpha", strategy="hybrid", rerank=True)
        with patch.object(retriever, "reranker", Reranker(loader=lambda: model)), \
             patch("app.services.rag_service.generate_answer",
                   return_value=dict(answer="[资料1]", model="mock", usage=None)) as chat:
            r = self.client.post("/rag/ask", json=dict(body, rejection={"rerank_min_score": -2.5}))
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["rejection"]["reason"], "rerank_unavailable")
            self.assertIn("服务", r.json()["answer"])
            self.assertEqual(r.json()["rejection"]["rerank_fallback"], "inference_failed")
            self.assertNotIn("SECRET", r.text)
            chat.assert_not_called()
            r = self.client.post("/rag/ask", json=body)
            self.assertTrue(r.json()["llm_called"])
            self.assertEqual(r.json()["rejection"]["rerank_fallback"], "inference_failed")
            chat.assert_called_once()
