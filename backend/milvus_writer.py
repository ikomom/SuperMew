"""文档向量化并写入 Milvus - 支持密集+稀疏向量"""

import logging

from embedding import EmbeddingService, embedding_service as _default_embedding_service
from milvus_client import MilvusManager

logger = logging.getLogger(__name__)


class MilvusWriter:
    """文档向量化并写入 Milvus 服务 - 支持混合检索"""

    MAX_EMBED_BATCH_SIZE = 10

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        milvus_manager: MilvusManager | None = None,
    ):
        self.embedding_service = embedding_service or _default_embedding_service
        self.milvus_manager = milvus_manager or MilvusManager()

    def write_documents(
        self, documents: list[dict], batch_size: int = 10, progress_callback=None
    ):
        if not documents:
            return

        all_texts = [doc["text"] for doc in documents]
        self.embedding_service.increment_add_documents(all_texts)

        batch_size = max(1, min(batch_size, self.MAX_EMBED_BATCH_SIZE))
        total = len(documents)
        total_batches = (total + batch_size - 1) // batch_size

        for i in range(0, total, batch_size):
            batch = documents[i : i + batch_size]
            texts = [doc["text"] for doc in batch]
            batch_no = (i // batch_size) + 1

            if progress_callback:
                progress_callback(
                    {
                        "type": "progress",
                        "stage": "embedding",
                        "label": f"正在向量化第 {batch_no}/{total_batches} 批",
                        "detail": f"本批 {len(batch)} 个叶子分块",
                        "current": batch_no,
                        "total": total_batches,
                    }
                )

            logger.info(
                "[Upload] embedding batch %d/%d size=%d",
                batch_no,
                total_batches,
                len(batch),
            )

            dense_embeddings, sparse_embeddings = (
                self.embedding_service.get_all_embeddings(texts)
            )
            if i == 0 and dense_embeddings:
                self.milvus_manager.init_collection(dense_dim=len(dense_embeddings[0]))

            insert_data = [
                {
                    "dense_embedding": dense_emb,
                    "sparse_embedding": sparse_emb,
                    "text": doc["text"],
                    "filename": doc["filename"],
                    "file_type": doc["file_type"],
                    "file_path": doc.get("file_path", ""),
                    "page_number": doc.get("page_number", 0),
                    "chunk_idx": doc.get("chunk_idx", 0),
                    "chunk_id": doc.get("chunk_id", ""),
                    "parent_chunk_id": doc.get("parent_chunk_id", ""),
                    "root_chunk_id": doc.get("root_chunk_id", ""),
                    "chunk_level": doc.get("chunk_level", 0),
                }
                for doc, dense_emb, sparse_emb in zip(
                    batch, dense_embeddings, sparse_embeddings
                )
            ]

            self.milvus_manager.insert(insert_data)

            if progress_callback:
                progress_callback(
                    {
                        "type": "progress",
                        "stage": "milvus_insert",
                        "label": f"已写入第 {batch_no}/{total_batches} 批",
                        "detail": f"累计 {min(i + len(batch), total)}/{total} 个叶子分块",
                        "current": batch_no,
                        "total": total_batches,
                    }
                )
