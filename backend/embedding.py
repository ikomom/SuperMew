"""文本向量化服务 - 支持本地/远程密集向量和持久化 BM25 稀疏向量"""

import json
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path

import requests
from dotenv import load_dotenv

_DEFAULT_HF_HOME = Path(r"D:\Resource\huggingface")
os.environ.setdefault("HF_HOME", os.getenv("EMBEDDING_HF_HOME", str(_DEFAULT_HF_HOME)))
os.environ.setdefault(
    "HUGGINGFACE_HUB_CACHE",
    os.getenv("HUGGINGFACE_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub")),
)
os.environ.setdefault(
    "SENTENCE_TRANSFORMERS_HOME",
    os.getenv(
        "SENTENCE_TRANSFORMERS_HOME",
        str(Path(os.environ["HF_HOME"]) / "sentence_transformers"),
    ),
)

from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

_DEFAULT_STATE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "bm25_state.json"
)


def _create_dense_embedder() -> HuggingFaceEmbeddings:
    model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    device = os.getenv("EMBEDDING_DEVICE", "cpu")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


class EmbeddingService:
    """文本向量化服务 - 密集向量本地模型 + BM25 稀疏向量（持久化统计）"""

    def __init__(self, state_path: Path | str | None = None):
        self._backend = os.getenv("EMBEDDING_BACKEND", "local").strip().lower()
        if self._backend not in {"local", "remote"}:
            raise ValueError("EMBEDDING_BACKEND 只支持 local 或 remote")

        self._embedder = _create_dense_embedder() if self._backend == "local" else None
        self._base_url = (os.getenv("BASE_URL") or "").rstrip("/")
        self._remote_model = os.getenv("EMBEDDER") or os.getenv(
            "REMOTE_EMBEDDING_MODEL"
        )
        self._api_key = os.getenv("ARK_API_KEY")
        self._state_path = Path(
            state_path or os.getenv("BM25_STATE_PATH", _DEFAULT_STATE_PATH)
        )
        self._lock = threading.Lock()

        self.k1 = 1.5
        self.b = 0.75

        self._vocab: dict[str, int] = {}
        self._vocab_counter = 0
        self._doc_freq: Counter[str] = Counter()
        self._total_docs = 0
        self._sum_token_len = 0
        self._avg_doc_len = 1.0

        self._load_state()

    def _recompute_avg_len(self) -> None:
        self._avg_doc_len = (
            self._sum_token_len / self._total_docs if self._total_docs > 0 else 1.0
        )

    def _load_state(self) -> None:
        path = self._state_path
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if raw.get("version") != 1:
            return
        self._vocab = {str(k): int(v) for k, v in raw.get("vocab", {}).items()}
        self._doc_freq = Counter(
            {str(k): int(v) for k, v in raw.get("doc_freq", {}).items()}
        )
        self._total_docs = int(raw.get("total_docs", 0))
        self._sum_token_len = int(raw.get("sum_token_len", 0))
        if self._vocab:
            self._vocab_counter = max(self._vocab.values()) + 1
        else:
            self._vocab_counter = 0
        self._recompute_avg_len()

    def _persist_unlocked(self) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "total_docs": self._total_docs,
            "sum_token_len": self._sum_token_len,
            "vocab": self._vocab,
            "doc_freq": dict(self._doc_freq),
        }
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._state_path)

    def increment_add_documents(self, texts: list[str]) -> None:
        if not texts:
            return
        with self._lock:
            for text in texts:
                tokens = self.tokenize(text)
                doc_len = len(tokens)
                self._sum_token_len += doc_len
                self._total_docs += 1
                for token in set(tokens):
                    if token not in self._vocab:
                        self._vocab[token] = self._vocab_counter
                        self._vocab_counter += 1
                    self._doc_freq[token] += 1
            self._recompute_avg_len()
            self._persist_unlocked()

    def increment_remove_documents(self, texts: list[str]) -> None:
        if not texts:
            return
        with self._lock:
            for text in texts:
                tokens = self.tokenize(text)
                doc_len = len(tokens)
                self._sum_token_len = max(0, self._sum_token_len - doc_len)
                self._total_docs = max(0, self._total_docs - 1)
                for token in set(tokens):
                    if token not in self._doc_freq:
                        continue
                    self._doc_freq[token] -= 1
                    if self._doc_freq[token] <= 0:
                        del self._doc_freq[token]
            self._recompute_avg_len()
            self._persist_unlocked()

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._backend == "local":
            try:
                if self._embedder is None:
                    raise Exception("本地 embedding 尚未初始化")
                return self._embedder.embed_documents(texts)
            except Exception as e:
                raise Exception(f"本地嵌入模型调用失败: {str(e)}") from e

        if not self._base_url or not self._remote_model or not self._api_key:
            raise Exception(
                "远程 embedding 缺少 BASE_URL、EMBEDDER/REMOTE_EMBEDDING_MODEL 或 ARK_API_KEY 配置"
            )

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        data = {"model": self._remote_model, "input": texts, "encoding_format": "float"}

        try:
            response = requests.post(
                f"{self._base_url}/embeddings",
                headers=headers,
                json=data,
                timeout=30,
            )
            response.raise_for_status()
            result = response.json()
            return [item["embedding"] for item in result["data"]]
        except requests.HTTPError as e:
            body = e.response.text[:1000] if e.response is not None else ""
            raise Exception(
                f"远程嵌入调用失败: HTTP {e.response.status_code if e.response is not None else 'unknown'}; model={self._remote_model}; response={body}"
            ) from e
        except requests.RequestException as e:
            raise Exception(f"远程嵌入调用失败: {str(e)}") from e

    def tokenize(self, text: str) -> list[str]:
        text = text.lower()
        tokens = []
        chinese_pattern = re.compile(r"[\u4e00-\u9fff]")
        english_pattern = re.compile(r"[a-zA-Z]+")
        i = 0
        while i < len(text):
            char = text[i]
            if chinese_pattern.match(char):
                tokens.append(char)
                i += 1
            elif english_pattern.match(char):
                match = english_pattern.match(text[i:])
                if match:
                    tokens.append(match.group())
                    i += len(match.group())
            else:
                i += 1
        return tokens

    def _sparse_vector_for_text_unlocked(self, text: str) -> tuple[dict, bool]:
        tokens = self.tokenize(text)
        doc_len = len(tokens)
        tf = Counter(tokens)
        sparse_vector: dict[int, float] = {}
        vocab_changed = False
        n = max(self._total_docs, 0)
        avg = max(self._avg_doc_len, 1.0)

        for token, freq in tf.items():
            if token not in self._vocab:
                self._vocab[token] = self._vocab_counter
                self._vocab_counter += 1
                vocab_changed = True

            idx = self._vocab[token]
            df = self._doc_freq.get(token, 0)
            if df == 0:
                idf = math.log((n + 1) / 1)
            else:
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)

            numerator = freq * (self.k1 + 1)
            denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / avg)
            score = idf * numerator / denominator
            if score > 0:
                sparse_vector[idx] = float(score)

        return sparse_vector, vocab_changed

    def get_sparse_embedding(self, text: str) -> dict:
        with self._lock:
            sparse_vector, vocab_changed = self._sparse_vector_for_text_unlocked(text)
            if vocab_changed:
                self._persist_unlocked()
        return sparse_vector

    def get_sparse_embeddings(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        with self._lock:
            out: list[dict] = []
            any_new_vocab = False
            for text in texts:
                sparse_vector, vocab_changed = self._sparse_vector_for_text_unlocked(
                    text
                )
                out.append(sparse_vector)
                any_new_vocab = any_new_vocab or vocab_changed
            if any_new_vocab:
                self._persist_unlocked()
        return out

    def get_all_embeddings(
        self, texts: list[str]
    ) -> tuple[list[list[float]], list[dict]]:
        dense_embeddings = self.get_embeddings(texts)
        sparse_embeddings = self.get_sparse_embeddings(texts)
        return dense_embeddings, sparse_embeddings


embedding_service = EmbeddingService()
