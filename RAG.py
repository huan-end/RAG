import json
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

#绝对路径
BASE_DIR = Path(__file__).resolve().parent.parent
EMBEDDING_MODEL = str(BASE_DIR / "models" / "text2vec-base-chinese")
RERANK_MODEL = str(BASE_DIR / "models" / "mmarco-mMiniLMv2-L12-H384-v1")

class RAGRetriever:
    """支持多个独立 Chroma Collection 的 RAG 检索器。"""
    def __init__(
        self,
        persist_directory: str = "VectorStore",
        embedding_model_name: str = EMBEDDING_MODEL,
        rerank_model_name: str = RERANK_MODEL,
    ) -> None:
        path = Path(persist_directory)
        path.mkdir(parents=True, exist_ok=True)

        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.reranker = CrossEncoder(rerank_model_name)
        self.client = chromadb.PersistentClient(path=str(path))

    #如果存在就直接获取，不存在就创建
    def get_collection(self, collection_name: str):
        """获取或创建独立 Collection。"""
        return self.client.get_or_create_collection(
            name=collection_name,
            #使用余弦相似度比较两个方向是否接近
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def load_chunks(file_path: str) -> list[dict[str, Any]]:
        """从 JSONL 文件读取 Chunk。"""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"未找到知识块文件：{path}")

        chunks = []

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"JSONL 第 {line_number} 行格式错误：{error}"
                    ) from error

                content = str(data.get("content", "")).strip()

                if not content:
                    continue

                metadata = data.get("metadata", {})

                if not isinstance(metadata, dict):
                    metadata = {}

                metadata.setdefault("source", path.name)
                metadata.setdefault("chunk_index", line_number)

                chunks.append(
                    {
                        "id": str(
                            data.get(
                                "id",
                                f"{path.stem}-{line_number:06d}",
                            )
                        ),
                        "content": content,
                        "metadata": metadata,
                    }
                )

        if not chunks:
            raise ValueError(f"知识库没有有效内容：{path}")

        return chunks

    @staticmethod
    def normalize_chunks(
        chunks: list[str | dict[str, Any]],
        id_prefix: str = "chunk",
    ) -> list[dict[str, Any]]:
        """统一字符串或字典形式的 Chunk。"""
        results = []

        for index, chunk in enumerate(chunks, start=1):
            if isinstance(chunk, str):
                content = chunk.strip()

                if content:
                    results.append(
                        {
                            "id": f"{id_prefix}-{index:06d}",
                            "content": content,
                            "metadata": {"chunk_index": index},
                        }
                    )

            elif isinstance(chunk, dict):
                content = str(chunk.get("content", "")).strip()

                if content:
                    metadata = chunk.get("metadata", {})

                    results.append(
                        {
                            "id": str(
                                chunk.get(
                                    "id",
                                    f"{id_prefix}-{index:06d}",
                                )
                            ),
                            "content": content,
                            "metadata": (
                                metadata
                                if isinstance(metadata, dict)
                                else {}
                            ),
                        }
                    )

            else:
                raise TypeError("Chunk 必须是字符串或字典")

        if not results:
            raise ValueError("没有可用的 Chunk")

        return results

    def embed(self, texts: str | list[str]):
        """生成归一化文本向量。"""
        return self.embedding_model.encode(
            texts,
            #向量归一化，统一不同长度
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

    def build_collection(
        self,
        collection_name: str,
        chunks: list[str | dict[str, Any]],
        batch_size: int = 32,
    ) -> int:
        """将 Chunk 写入指定 Collection。"""
        collection = self.get_collection(collection_name)
        chunks = self.normalize_chunks(chunks, collection_name)

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            documents = [chunk["content"] for chunk in batch]

            #增量更新（ID不存在就插入，已存在就更新）：id,本文，附加信息，文本向量
            collection.upsert(
                ids=[chunk["id"] for chunk in batch],
                documents=documents,
                metadatas=[chunk["metadata"] for chunk in batch],
                embeddings=self.embed(documents),
            )

        return collection.count()

    def build_collection_from_jsonl(
        self,
        collection_name: str,
        file_path: str,
        batch_size: int = 64,
    ) -> int:
        """从 JSONL 文件构建独立 Collection。"""
        return self.build_collection(
            collection_name=collection_name,
            chunks=self.load_chunks(file_path),
            batch_size=batch_size,
        )

    def retrieve(
        self,
        collection_name: str,
        query: str,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """在指定 Collection 中进行向量召回。"""
        query = query.strip()

        if not query:
            raise ValueError("查询内容不能为空")

        collection = self.get_collection(collection_name)
        collection_size = collection.count()

        if collection_size == 0:
            return []

        arguments = {
            "query_embeddings": [self.embed(query)],
            "n_results": min(top_k, collection_size),
            "include": ["documents", "metadatas", "distances"],
        }

        if where:
            arguments["where"] = where

        result = collection.query(**arguments)

        return [
            {
                "id": chunk_id,
                "content": document,
                "metadata": metadata or {},
                "distance": float(distance),
                "collection_name": collection_name,
            }
            for chunk_id, document, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]

    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """使用 CrossEncoder 对召回结果重新排序。"""
        if not documents:
            return []

        scores = self.reranker.predict(
            [[query, document["content"]] for document in documents]
        )

        results = []

        for document, score in zip(documents, scores):
            item = document.copy()
            item["rerank_score"] = float(score)
            results.append(item)

        return sorted(
            results,
            key=lambda item: item["rerank_score"],
            reverse=True,
        )[:top_k]

    def search(
        self,
        collection_name: str,
        query: str,
        retrieve_k: int = 10,
        rerank_k: int = 3,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """单 Collection：向量召回后进行重排。"""
        documents = self.retrieve(
            collection_name=collection_name,
            query=query,
            top_k=retrieve_k,
            where=where,
        )

        return self.rerank(query, documents, rerank_k)

    def search_multiple(
        self,
        collection_names: list[str],
        query: str,
        retrieve_k_per_collection: int = 5,
        rerank_k: int = 5,
    ) -> list[dict[str, Any]]:
        """多个 Collection 分别召回后进行统一重排。"""
        documents = []

        for collection_name in collection_names:
            documents.extend(
                self.retrieve(
                    collection_name=collection_name,
                    query=query,
                    top_k=retrieve_k_per_collection,
                )
            )

        return self.rerank(query, documents, rerank_k)

    def list_collections(self) -> list[str]:
        """返回当前数据库内的 Collection 名称。"""
        return [
            collection.name
            if hasattr(collection, "name")
            else str(collection)
            for collection in self.client.list_collections()
        ]
