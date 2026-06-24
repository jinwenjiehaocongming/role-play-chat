#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
混合检索模块（Hybrid Retrieval）
- BM25Index: 轻量级 BM25 稀疏索引（支持中文）
- HybridRetriever: 向量检索 + BM25 + RRF 融合 + LLM 重排序
"""

import re
import math
import pickle
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from langchain_openai import ChatOpenAI


# ============================================================================
#  中文分词工具
# ============================================================================

def tokenize_chinese(text: str) -> List[str]:
    """
    中文混合分词：字符 bigram + 英文词。
    不使用 unigram，避免单字噪声过高。
    不依赖 jieba，轻量且对 BM25 足够有效。
    """
    text = text.lower().strip()
    tokens: List[str] = []

    # 1. 提取英文单词和数字
    for match in re.finditer(r'[a-zA-Z0-9]+', text):
        tokens.append(match.group())

    # 2. 提取中文字符序列
    chinese_chars = re.findall(r'[一-鿿]', text)

    # 3. 仅使用 bigram（双字组合，避免单字噪声）
    for i in range(len(chinese_chars) - 1):
        tokens.append(chinese_chars[i] + chinese_chars[i + 1])

    return tokens


# ============================================================================
#  BM25 索引
# ============================================================================

class BM25Index:
    """
    轻量 BM25 索引，专为中文文本优化。

    参数:
        k1: 词频饱和参数 (默认 1.5)
        b:  文档长度归一化参数 (默认 0.75)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: List[str] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_lengths: List[int] = []
        self.avgdl: float = 0.0
        self.idf: Dict[str, float] = {}
        self.N: int = 0

    def index(self, documents: List[str]):
        """构建 BM25 索引"""
        self.documents = list(documents)
        self.N = len(self.documents)
        if self.N == 0:
            return

        self.doc_tokens = [tokenize_chinese(doc) for doc in self.documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_lengths) / self.N

        # 计算 IDF
        df: Dict[str, int] = {}
        for tokens in self.doc_tokens:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1

        self.idf = {
            token: math.log((self.N - freq + 0.5) / (freq + 0.5) + 1.0)
            for token, freq in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        搜索并返回 [(文档索引, BM25分数), ...]，按分数降序排列。
        """
        if self.N == 0:
            return []

        query_tokens = tokenize_chinese(query)
        scores: List[Tuple[int, float]] = []

        for idx in range(self.N):
            score = 0.0
            doc_len = self.doc_lengths[idx]
            if doc_len == 0:
                continue
            doc_tokens = self.doc_tokens[idx]

            for token in query_tokens:
                idf = self.idf.get(token, 0.0)
                if idf == 0.0:
                    continue
                tf = doc_tokens.count(token)
                if tf == 0:
                    continue
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                # 使用 IDF² 大幅强化稀有词，抑制常见词噪声（中文 bigram 噪声较多）
                score += idf * idf * numerator / denominator

            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def save(self, path: Path):
        """持久化到磁盘"""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'doc_tokens': self.doc_tokens,
                'doc_lengths': self.doc_lengths,
                'avgdl': self.avgdl,
                'idf': self.idf,
                'N': self.N,
                'k1': self.k1,
                'b': self.b,
            }, f)

    @classmethod
    def load(cls, path: Path) -> 'BM25Index':
        """从磁盘加载"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        index = cls(k1=data['k1'], b=data['b'])
        index.documents = data['documents']
        index.doc_tokens = data['doc_tokens']
        index.doc_lengths = data['doc_lengths']
        index.avgdl = data['avgdl']
        index.idf = data['idf']
        index.N = data['N']
        return index


# ============================================================================
#  混合检索器
# ============================================================================

def reciprocal_rank_fusion(
    vector_results: List[Tuple[str, float]],
    bm25_results: List[Tuple[str, float]],
    k: int = 60,
    vector_weight: float = 0.7,
) -> List[Tuple[str, float]]:
    """
    加权 RRF (Reciprocal Rank Fusion) 融合两路检索结果。

    向量检索在语义匹配上更可靠，给予更高权重（默认 0.7）。
    BM25 作为关键词补充，权重较低（默认 0.3）。

    输入:
        vector_results: [(parent_text, score)]
        bm25_results:   [(parent_text, score)]
        k:              RRF 常数
        vector_weight:  向量检索权重 (0~1)

    返回:
        [(parent_text, fused_score), ...] 按分数降序
    """
    scores: Dict[str, float] = {}
    bm25_weight = 1.0 - vector_weight

    for rank, (text, _) in enumerate(vector_results):
        scores[text] = scores.get(text, 0.0) + vector_weight / (k + rank + 1)

    for rank, (text, _) in enumerate(bm25_results):
        scores[text] = scores.get(text, 0.0) + bm25_weight / (k + rank + 1)

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused


class HybridRetriever:
    """
    混合检索器：向量检索 + BM25 → RRF 融合 → LLM 重排序

    用法:
        retriever = HybridRetriever(llm, embed_func, chroma_collection, bm25_index)
        results = await retriever.retrieve("秧秧喜欢吃什么", top_k=3)
    """

    def __init__(
        self,
        llm: ChatOpenAI,
        embed_func: OpenAIEmbeddingFunction,
        collection,  # ChromaDB collection
        bm25_index: BM25Index,
        vector_k: int = 10,
        bm25_k: int = 10,
        fusion_k: int = 100,
        vector_weight: float = 0.7,
    ):
        self.llm = llm
        self.embed_func = embed_func
        self.collection = collection
        self.bm25 = bm25_index
        self.vector_k = vector_k
        self.bm25_k = bm25_k
        self.fusion_k = fusion_k
        self.vector_weight = vector_weight

    def _vector_search(self, query: str) -> List[Tuple[str, float]]:
        """
        向量检索：返回 [(parent_text, similarity_score), ...]，已去重。
        """
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=self.vector_k,
                include=["metadatas", "distances"]
            )
        except Exception as e:
            print(f"⚠️ 向量检索失败: {e}")
            return []

        metadatas = results.get('metadatas', [[]])[0]
        distances = results.get('distances', [[]])[0]

        vector_hits: List[Tuple[str, float]] = []
        seen: set = set()
        for meta, dist in zip(metadatas, distances):
            parent_text = meta.get("parent_text", "")
            if not parent_text or parent_text in seen:
                continue
            seen.add(parent_text)
            # 距离转相似度 (cosine distance ∈ [0, 2], 0 = identical)
            similarity = 1.0 - (dist / 2.0)
            vector_hits.append((parent_text, similarity))

        # 按相似度降序
        vector_hits.sort(key=lambda x: x[1], reverse=True)
        return vector_hits

    def _bm25_search(self, query: str) -> List[Tuple[str, float]]:
        """BM25 关键词检索：返回 [(parent_text, bm25_score), ...]"""
        raw = self.bm25.search(query, top_k=self.bm25_k)
        return [(self.bm25.documents[idx], score) for idx, score in raw]

    async def _rerank_with_llm(
        self,
        query: str,
        candidates: List[Tuple[str, float]],
        top_k: int = 3,
    ) -> List[Tuple[str, float]]:
        """
        LLM 重排序：对候选文档逐一打分，返回 top_k。

        返回: [(parent_text, relevance_score), ...]，按分数降序
        """
        if len(candidates) <= top_k:
            return candidates

        # 对每个候选文档请求 LLM 评分
        scored: List[Tuple[str, float]] = []
        for doc_text, _ in candidates:
            doc_snippet = doc_text[:600]

            prompt = f"""你是一个检索相关性评判专家。请评估以下文档与用户问题的相关程度。

用户问题：{query}

文档内容：
{doc_snippet}

请仅输出一个 1-10 的整数分数（10=完全相关，1=完全不相关），不要输出任何其他内容。"""

            try:
                response = await self.llm.ainvoke([("human", prompt)])
                score_str = response.content.strip()
                numbers = re.findall(r'\d+', score_str)
                relevance = int(numbers[0]) if numbers else 5
                relevance = max(1, min(10, relevance))
                scored.append((doc_text, float(relevance)))
            except Exception as e:
                print(f"⚠️ 重排序评分失败: {e}")
                scored.append((doc_text, 5.0))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    async def retrieve(
        self,
        query: str,
        top_k: int = 3,
        use_bm25: bool = True,
        use_rerank: bool = False,
    ) -> Dict[str, Any]:
        """
        混合检索主入口。

        参数:
            query:      用户查询
            top_k:      最终返回的文档数量
            use_bm25:   是否启用 BM25 混合检索
            use_rerank: 是否启用 LLM 重排序

        返回:
            {
                "parent_texts": [str, ...],              # 最终返回的父块文本列表
                "vector_hits": [(text, score), ...],     # 向量检索命中
                "bm25_hits": [(text, score), ...],       # BM25 命中
                "fused": [(text, score), ...],           # RRF 融合结果
                "reranked": [(text, score), ...],        # 重排序结果
                "mode": str,                             # 实际使用的模式
            }
        """
        # 1. 向量检索
        vector_hits = self._vector_search(query)

        # 2. BM25 检索
        bm25_hits = self._bm25_search(query) if use_bm25 else []

        # 3. RRF 融合
        if use_bm25 and bm25_hits:
            fused = reciprocal_rank_fusion(
                vector_hits, bm25_hits, self.fusion_k, self.vector_weight
            )
            mode = "hybrid"
        else:
            # 纯向量模式：直接用向量分数排序
            fused = list(vector_hits)
            mode = "vector_only"

        # 4. LLM 重排序（可选）
        if use_rerank and fused:
            reranked = await self._rerank_with_llm(query, fused, top_k)
            mode += "+rerank"
            parent_texts = [text for text, _ in reranked]
        else:
            reranked = []
            parent_texts = [text for text, _ in fused[:top_k]]

        return {
            "parent_texts": parent_texts,
            "vector_hits": vector_hits,
            "bm25_hits": bm25_hits,
            "fused": fused,
            "reranked": reranked,
            "mode": mode,
        }
