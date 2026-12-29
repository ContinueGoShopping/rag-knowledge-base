"""Offline presentation contract tests with a temporary catalog and local vectors."""
from importlib.util import find_spec
import os
import unittest
from unittest.mock import patch

from app.services import retriever
from tests.test_document_lifecycle import LifecycleCase


class PresentationTests(LifecycleCase):
    def test_comparison_shares_embedding_and_preserves_version(self):
        doc = self.publish("Alpha E701")
        with patch.object(retriever.reranker, "load", side_effect=OSError), patch(
                "app.services.rag_service.generate_answer", side_effect=AssertionError):
            r = self.client.post("/console/compare", json={"question":"E701"})
        self.assertEqual(r.status_code, 200, r.text)
        self.query_embed.assert_called_once()
        result = r.json()
        self.assertEqual(result["depth"], 5)
        for route in ("dense","bm25","rrf","reranked"):
            hit, = result["candidates"][route]
            self.assertEqual(hit["version_id"],doc["version_id"])
            self.assertEqual(hit["text"],"Alpha E701")
        self.assertEqual(hit["rerank_status"],"fallback")
        self.assertEqual(set(hit["routes"]),{"dense","bm25"})
        self.assertEqual(self.client.get("/console/documents").json()[0]["active_chunks"],1)
        self.client.delete("/documents/"+doc["document_id"])
        row = self.client.post("/console/compare", json={"question":"E701"}).json()
        self.assertFalse(any(row["candidates"].values()))

    def test_ask_returns_exact_evidence_and_usage(self):
        self.publish("Alpha")
        answer = dict(answer="Alpha[资料1][资料9]",model="fake",usage={"total_tokens":7})
        with patch("app.services.rag_service.generate_answer",return_value=answer) as llm:
            result = self.client.post("/console/ask",json={"question":"Alpha"}).json()
        llm.assert_called_once()
        self.assertEqual(result["cited_ids"],[1])
        self.assertEqual(result["invalid_citations"],[9])
        self.assertEqual(result["usage"],answer["usage"])
        hit, = result["retrieved_sources"]
        self.assertEqual((hit["original_filename"],hit["text"]),("doc.txt","Alpha"))
        self.assertEqual(set(result["timings"]),{"search","chat","total"})

    def test_empty_and_rerank_failure_do_not_generate(self):
        with patch("app.services.rag_service.generate_answer",side_effect=AssertionError), patch.object(
                retriever.reranker,"load",side_effect=OSError):
            result = self.client.post("/console/ask",json={"question":"Alpha"}).json()
            self.assertEqual(result["rejection"]["reason"],"no_candidates")
            self.query_embed.assert_not_called()
            self.publish("Alpha")
            body = dict(question="Alpha",strategy="hybrid",rerank=True,rejection={"rerank_min_score":-2.5})
            result = self.client.post("/console/ask",json=body).json()
            self.assertEqual(result["rejection"]["reason"],"rerank_unavailable")
            self.assertFalse(result["llm_called"])

    def test_bad_input_missing_configuration(self):
        with patch.dict(os.environ,ZHIPU_API_KEY="",ZHIPU_CHAT_MODEL=""):
            self.assertEqual(self.client.get("/console/status").json(),{"embedding":False,"chat":False})
        for body in ({"question":" "},{"question":"A","top_k":21}):
            self.assertEqual(self.client.post("/console/compare",json=body).status_code,422)
        self.query_embed.assert_not_called()


@unittest.skipUnless(find_spec("streamlit"), "Install requirements-ui.txt to exercise the UI")
class DemoTests(unittest.TestCase):
    def test_replays_and_local_search_without_network(self):
        from ui.common import archive, replay, ROUTES
        from ui.questions import offline
        from ui.dashboard import CASES
        with patch("httpx.Client.request",side_effect=AssertionError):
            docs, questions, data = archive()
            self.assertEqual(len(docs),30)
            self.assertEqual(set(questions),set(data["cases"]))
            for split, ids in CASES.items():
                self.assertTrue(all(questions[i]["split"]==split for i in ids))
            for key in questions:
                row = replay(key)
                for route in ROUTES:
                    hits = row["candidates"][route]
                    self.assertEqual([h["rank"] for h in hits],list(range(1,len(hits)+1)))
                    for hit in hits:
                        self.assertTrue(hit["text"])
            self.assertEqual(offline(questions["release_3"]["question"],3)["key"],"release_3")
            self.assertTrue(offline("E701",3)["hits"])
            self.assertFalse(offline("!?",3)["hits"])

    def test_http_errors_are_not_retried(self):
        from ui.common import request, ApiError
        import httpx
        for error in (httpx.ConnectError("private"),httpx.ReadTimeout("private")):
            with patch("ui.common.connection") as connect, self.assertRaises(ApiError) as err:
                call = connect.return_value.request
                call.side_effect = error
                request("/console/ask","POST")
            self.assertNotIn("private",str(err.exception))
            call.assert_called_once()

    def test_reruns_never_resubmit_comparison_or_question(self):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest
        from ui.common import replay
        import httpx

        posts = []

        def respond(method, url, **kwargs):
            if method == "GET":
                return httpx.Response(200, json={"embedding": True, "chat": True})
            path = url.split("/")[-1]
            posts.append(path)
            if path == "compare":
                return httpx.Response(200, json=replay("release_3"))
            decision = dict(reason="no_candidates", threshold=None, rejected=True, rerank_fallback=None)
            return httpx.Response(200, json=dict(question="Alpha", rejection=decision, retrieved_sources=[],
                                                timings=dict(search=7, total=11), usage=None))

        with patch("ui.common.connection") as connect:
            connect.return_value.request.side_effect = respond
            script = Path(__file__).resolve().parents[1] / "streamlit_app.py"
            page = AppTest.from_file(str(script), default_timeout=20).run()
            self.assertFalse(page.exception)
            page.segmented_control[0].set_value("实时服务").run()
            for label in ("开始对比", "提交问题"):
                if label == "提交问题":
                    page.button(key="nav_forum").click().run()
                page.text_input[0].set_value("Alpha")
                next(b for b in page.button if b.label == label).click().run()
                self.assertFalse(page.exception)
                page.run()
                self.assertFalse(page.exception)
            self.assertTrue(page.info)
            self.assertEqual(posts, ["compare", "ask"])

    def test_offline_dashboard_and_document_pages(self):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest
        from ui.common import archive

        script = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        with patch("httpx.Client.request", side_effect=AssertionError):
            page = AppTest.from_file(str(script), default_timeout=20).run()
            page.button(key="nav_bar_chart").click().run()
            self.assertFalse(page.exception)
            for split, size in (("test", 30), ("dev", 70)):
                page.segmented_control(key="dashboard_split").set_value(split).run()
                self.assertFalse(page.exception)
                summary = archive()[2]["summaries"][split]
                self.assertEqual(summary["questions"], size)
                self.assertEqual(len(summary["strategies"]), 5)
                self.assertEqual(len(summary["chunks"]), 4)
                self.assertEqual(len(summary["gates"]), 3)
                self.assertTrue(any(f"{summary['answerable']} 道可回答题" in item.proto.body
                                    for item in page.get("html")))
            page.button(key="nav_folder_open").click().run()
            self.assertFalse(page.exception)
            self.assertEqual(len(page.selectbox[0].options), 30)
