#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
角色知识库检索测试脚本（支持 HyDE）
功能：测试指定角色的知识库检索效果，可自定义问题列表。
用法：python test_character_retrieval.py [角色名]
若不指定角色名，则交互选择。
"""

import os
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv(project_root / ".env")

# ---------- 配置 ----------
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
if not api_key:
    raise ValueError("请设置 DASHSCOPE_API_KEY")

# 初始化 LLM（用于 HyDE）
llm = ChatOpenAI(
    model="qwen-turbo",
    api_key=api_key,
    base_url=base_url,
    temperature=0.1,
)

CHARACTER_BASE = project_root / "character_data"

def generate_hypothetical(query: str) -> str:
    """生成 HyDE 假设答案"""
    prompt = f"问题：{query}\n请用1-2句话直接生成一个可能的答案，包含明确的主语和事实。不要解释，不要对话。"
    response = llm.invoke([("human", prompt)])
    return response.content.strip()

def test_retrieval(character_name: str, use_hyde: bool = True, top_k: int = 5):
    """
    测试角色知识库检索
    - character_name: 角色名
    - use_hyde: 是否启用 HyDE
    - top_k: 返回最相似的 k 个事实
    """
    char_dir = CHARACTER_BASE / character_name
    chroma_path = char_dir / "chroma_db"
    if not chroma_path.exists():
        print(f"❌ 向量库不存在: {chroma_path}")
        print("   请先运行 python scripts/build_character_index.py 构建索引")
        return

    embed_func = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-v4",
        api_base=base_url,
    )
    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_collection(
        name=f"{character_name}_knowledge",
        embedding_function=embed_func
    )

    # 预置测试问题（与秧秧相关）
    test_queries = [
        "秧秧的代号是什么？",
        "秧秧属于哪个组织？",
        "秧秧的外貌特征有哪些？",
        "秧秧的武器是什么？",
        "秧秧的性格特点是什么？",
        "秧秧有什么特殊能力？",
        "秧秧的母亲送给她什么礼物？",
        "秧秧的生日是什么时候？",
        "秧秧的瞳色是什么？",
        "秧秧的发色是什么？",
        "秧秧的称号是什么？",
        "秧秧最喜欢什么食物？",
        "秧秧的职位是什么？",
        "秧秧的年龄多大？",
        "秧秧的故乡是哪里？",
    ]

    print(f"\n🔍 测试角色 [{character_name}] 的知识库检索 (HyDE: {'启用' if use_hyde else '禁用'})\n")
    print("=" * 70)

    for query in test_queries:
        print(f"📝 用户问题: {query}")
        if use_hyde:
            # 生成 HyDE 假设答案
            hyde_doc = generate_hypothetical(query)
            print(f"   🤖 HyDE 假设答案: {hyde_doc}")
            search_text = hyde_doc
        else:
            search_text = query

        # 检索
        results = collection.query(
            query_texts=[search_text],
            n_results=top_k,
            include=["documents", "distances"]
        )
        documents = results['documents'][0]
        distances = results['distances'][0]

        print(f"   ✅ 检索结果 (Top {top_k}):")
        for idx, (doc, dist) in enumerate(zip(documents, distances)):
            similarity = 1 - dist
            print(f"      {idx+1}. 相似度: {similarity:.4f}  |  {doc[:100]}{'...' if len(doc)>100 else ''}")
        print("-" * 70)

def list_characters():
    """列出所有可用的角色名"""
    if not CHARACTER_BASE.exists():
        return []
    return [d.name for d in CHARACTER_BASE.iterdir() if d.is_dir() and (d / "chroma_db").exists()]

def select_character():
    chars = list_characters()
    if not chars:
        print("⚠️ 未找到任何已构建索引的角色。")
        return None
    print("📚 可用的角色：")
    for i, name in enumerate(chars, 1):
        print(f"  {i}. {name}")
    while True:
        choice = input(f"请输入角色编号 (1-{len(chars)})：")
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(chars):
                return chars[idx]
        print("❌ 无效选择，请重新输入。")

# ---------- 主入口 ----------
if __name__ == "__main__":
    character = None
    # 支持命令行参数
    if len(sys.argv) > 1:
        character = sys.argv[1]
        char_dir = CHARACTER_BASE / character
        if not (char_dir / "chroma_db").exists():
            print(f"❌ 角色 {character} 的索引不存在，请先构建。")
            sys.exit(1)
    else:
        character = select_character()
        if not character:
            sys.exit(0)

    # 可在此手动开关 HyDE
    use_hyde = True   # 改为 False 则禁用 HyDE
    test_retrieval(character, use_hyde=use_hyde, top_k=3)