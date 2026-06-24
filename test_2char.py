#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
角色知识库检索对比测试
- 纯向量检索（基线）
- 混合检索（向量 + BM25 + RRF）
- 混合检索 + LLM 重排序
"""

import os
import sys
import asyncio
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from src.retrieval import HybridRetriever, BM25Index, reciprocal_rank_fusion

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
if not api_key:
    raise ValueError("请设置 DASHSCOPE_API_KEY")

CHARACTER_BASE = project_root / "character_data"

# 测试查询集（覆盖不同检索场景）
TEST_QUERIES = [
    # 精确匹配类 - 测试 BM25 优势
    "秧秧的武器是什么",
    "秧秧的共鸣能力叫什么",
    "秧秧喜欢吃什么",

    # 语义理解类 - 测试向量检索优势
    "秧秧的性格是怎样的",
    "秧秧有什么烦恼",
    "秧秧为什么离开家乡",

    # 混合场景 - 需要关键词+语义
    "秧秧和漂泊者的关系",
    "风对秧秧有什么意义",
    "秧秧的超频是什么情况",

    # 长问题 - 测试复杂查询
    "秧秧小时候经历过什么危险的事情",
    "秧秧加入踏白的原因是什么",
]


def select_character():
    """选择已构建索引的角色"""
    if not CHARACTER_BASE.exists():
        print(f"❌ 角色目录不存在: {CHARACTER_BASE}")
        return None
    chars = [
        d.name for d in CHARACTER_BASE.iterdir()
        if d.is_dir() and (d / "chroma_db").exists() and (d / "bm25_index.pkl").exists()
    ]
    if not chars:
        print("⚠️ 未找到同时包含 chroma_db 和 bm25_index 的角色目录。")
        print("   请先运行: python scripts/build_character_index.py")
        return None
    print("📚 可用的角色（已构建完整索引）：")
    for i, name in enumerate(chars, 1):
        print(f"  {i}. {name}")
    while True:
        choice = input(f"请输入角色编号 (1-{len(chars)}): ")
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(chars):
                return chars[idx]
        print("❌ 无效选择，请重新输入。")


def vector_only_search(collection, query: str, top_k: int = 3) -> list:
    """纯向量检索（作为基线对比），返回 [(text, similarity), ...]"""
    results = collection.query(
        query_texts=[query],
        n_results=top_k * 2,  # 多取一些，因为要去重父块
        include=["metadatas", "distances"]
    )
    parent_texts = []
    seen = set()
    metadatas = results.get('metadatas', [[]])[0]
    distances = results.get('distances', [[]])[0]
    for meta, dist in zip(metadatas, distances):
        parent = meta.get("parent_text", "")
        if parent and parent not in seen:
            similarity = 1.0 - (dist / 2.0)  # cosine distance ∈ [0,2]
            parent_texts.append((parent, similarity))
            seen.add(parent)
        if len(parent_texts) >= top_k:
            break
    return parent_texts


def print_result(header: str, texts_with_scores: list, max_len: int = 150):
    """格式化打印检索结果"""
    print(f"\n{'='*70}")
    print(f"  {header}")
    print(f"{'='*70}")
    if not texts_with_scores:
        print("  (无结果)")
        return
    for i, item in enumerate(texts_with_scores, 1):
        text, score = item
        preview = text[:max_len].replace('\n', ' ')
        print(f"  [{i}] score={score:.4f}")
        print(f"      {preview}{'...' if len(text) > max_len else ''}")


async def test_all_modes(character_name: str, queries: list):
    """对单个角色的所有查询，对比三种检索模式"""
    chroma_path = CHARACTER_BASE / character_name / "chroma_db"
    bm25_path = CHARACTER_BASE / character_name / "bm25_index.pkl"

    if not chroma_path.exists():
        print(f"❌ 向量库不存在: {chroma_path}")
        return
    if not bm25_path.exists():
        print(f"❌ BM25 索引不存在: {bm25_path}")
        return

    # 初始化组件
    print(f"\n🔧 初始化检索组件...")

    embed_func = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-v4",
        api_base=base_url,
    )

    llm = ChatOpenAI(
        model="qwen-turbo",
        api_key=api_key,
        base_url=base_url,
        temperature=0.1,
    )

    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_collection(
        name=f"{character_name}_knowledge",
        embedding_function=embed_func,
    )

    bm25 = BM25Index.load(bm25_path)
    retriever = HybridRetriever(
        llm=llm,
        embed_func=embed_func,
        collection=collection,
        bm25_index=bm25,
    )

    print(f"   ✅ 向量库: {collection.count()} 个子块")
    print(f"   ✅ BM25:   {bm25.N} 个父块")
    print(f"   ✅ LLM:    qwen-turbo\n")

    # 逐个查询测试
    for qi, query in enumerate(queries, 1):
        print(f"\n{'#'*70}")
        print(f"  📝 [{qi}/{len(queries)}] {query}")
        print(f"{'#'*70}")

        # ---- 模式 A: 纯向量 ----
        vec_results = vector_only_search(collection, query, top_k=3)
        print_result("A. 纯向量检索 (Vector Only)", vec_results)

        # ---- 模式 B: 混合检索（向量 + BM25 + RRF） ----
        hybrid_result = await retriever.retrieve(
            query, top_k=3, use_bm25=True, use_rerank=False
        )
        print_result(f"B. 混合检索 ({hybrid_result['mode']})", hybrid_result["fused"][:3])

        # ---- 模式 C: 混合 + LLM 重排序 ----
        rerank_result = await retriever.retrieve(
            query, top_k=3, use_bm25=True, use_rerank=True
        )
        print_result(f"C. 混合 + 重排序 ({rerank_result['mode']})", rerank_result["reranked"])

        print(f"\n{'-'*70}")

    # 总结
    print(f"\n\n{'='*70}")
    print(f"  测试完成！共测试 {len(queries)} 个查询 × 3 种模式")
    print(f"  角色: {character_name}")
    print(f"{'='*70}")


async def main():
    print("🔍 角色知识库检索对比测试\n")
    print("测试三种检索模式：")
    print("  A. 纯向量检索（基线）")
    print("  B. 混合检索（向量 + BM25 + RRF 融合）")
    print("  C. 混合检索 + LLM 重排序\n")

    character = select_character()
    if character:
        await test_all_modes(character, TEST_QUERIES)
    else:
        print("👋 退出程序。")


if __name__ == "__main__":
    asyncio.run(main())
