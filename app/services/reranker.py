"""Optional local pair scoring. No download, external API or model import at startup."""
import json
import logging
import math
from threading import Lock

from app.core.config import MODEL_DIR
from app.core.timing import stage

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
WEIGHTS = "model_quint8_avx2.onnx"
DEFAULT_POOL = 5


class OnnxScorer:
    """XLM-R sequence classifier. The raw output is a logit, not a probability."""

    def __init__(self, directory, max_length=512, threads=4):
        import onnxruntime as ort
        from tokenizers import Padding, Tokenizer, Truncation

        config = json.loads((directory / "config.json").read_bytes())
        pad = config["pad_token_id"]
        # XLM-R non-padding position indices start at pad_token_id + 1.
        self.limit = min(max_length, config["max_position_embeddings"] - pad - 1)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json")).compile()
        self.padding = Padding(pad_id=pad, pad_token=self.tokenizer.id_to_token(pad))
        self.truncation = Truncation(self.limit, strategy="longest_first", direction="right")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / WEIGHTS), sess_options=options,
                                            providers=["CPUExecutionProvider"])

    def predict(self, question, texts):
        import numpy as np

        pairs = [(question, text) for text in texts]
        encoded = self.tokenizer.encode_batch(pairs, truncation=None, padding=self.padding)
        lengths = [sum(e.attention_mask) for e in encoded]
        if max(lengths) > self.limit:
            encoded = self.tokenizer.encode_batch(pairs, truncation=self.truncation, padding=self.padding)
        inputs = {"input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                  "attention_mask": np.asarray([e.attention_mask for e in encoded], dtype=np.int64)}
        logits, = self.session.run(["logits"], inputs)
        if logits.shape != (len(texts), 1):
            raise ValueError("Unexpected classifier output")
        return [(float(logit), length, sum(e.attention_mask))
                for logit, length, e in zip(logits[:, 0], lengths, encoded, strict=True)]


class Reranker:
    def __init__(self, batch_size=5, loader=None):
        if type(batch_size) is not int or not 1 <= batch_size <= 16:
            raise ValueError("Invalid batch size")
        self.batch_size = batch_size
        self._loader = loader or self._local
        self._model = None
        self._lock = Lock()
        self._inference = Lock()

    @staticmethod
    def _local():
        return OnnxScorer(MODEL_DIR)

    def load(self):
        with self._lock:
            if self._model is None:
                with stage("rerank_load"):
                    self._model = self._loader()
            return self._model

    def unload(self):
        with self._lock:
            self._model = None

    def rerank(self, question, candidates, top_k=3):
        """Keep original metadata. If any batch fails, discard all scores for this query."""
        if type(top_k) is not int or top_k < 1:
            raise ValueError("Invalid top_k")
        if not candidates:
            return []
        original = [dict(c, pre_rerank_rank=c["rank"]) for c in candidates]
        reason = "load_failed"
        try:
            model = self.load()
            reason = "inference_failed"
            scored = []
            # Bound peak working memory under concurrent HTTP requests.
            with self._inference, stage("rerank_inference"):
                for i in range(0, len(original), self.batch_size):
                    batch = original[i:i+self.batch_size]
                    outputs = model.predict(question, [c["text"] for c in batch])
                    for c, (score, length, used) in zip(batch, outputs, strict=True):
                        if not math.isfinite(score) or not 0 < used <= length:
                            raise ValueError("Invalid reranker output")
                        scored.append(dict(c, rerank_score=score, rerank_status="ok",
                                           rerank_tokens=used, rerank_truncated=length > used,
                                           rerank_original_tokens=length))
            ordered = sorted(scored, key=lambda c: (-c["rerank_score"], c["pre_rerank_rank"]))
        except Exception as exc:
            logging.getLogger("rag").warning("rerank_fallback reason=%s error=%s", reason, type(exc).__name__)
            ordered = [dict(c, rerank_status="fallback", rerank_reason=reason) for c in original]
        return [dict(c, rank=i) for i, c in enumerate(ordered[:top_k], 1)]


reranker = Reranker()
