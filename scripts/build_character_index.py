#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
角色知识库构建脚本（混合检索版）
- 结构感知分块：识别文档自然章节边界
- 父子文档索引：子块向量化存入 ChromaDB，父块完整保留
- BM25 稀疏索引：对父块建立关键词索引
- 元数据提取：每块标注所属章节、类别
"""

import os
import sys
import re
import shutil
from pathlib import Path
from typing import List, Dict, Tuple

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

from src.retrieval import BM25Index

load_dotenv(project_root / ".env")

# ---------- 配置 ----------
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
if not api_key:
    raise ValueError("请设置 DASHSCOPE_API_KEY")

CHARACTER_BASE = project_root / "character_data"

# 父块 / 子块参数
PARENT_SIZE = 800      # 父块目标大小（字符）
PARENT_OVERLAP = 80    # 父块重叠
CHILD_SIZE = 250       # 子块目标大小
CHILD_OVERLAP = 30     # 子块重叠

# ---------- 结构感知解析 ----------

# 已知章节标题模式（按优先级排列）
SECTION_PATTERNS = [
    # 编号条目（心声1, 闲趣2, 入队3, 突破4, 凝音1, 秧秧的信1：）
    (r'^(心声|闲趣|入队|突破|凝音|初奏|自我介绍|生日祝福)\d*$', 'numbered'),
    (r'^[^，。！？；：、\w\d]{2,15}$', 'short_header'),  # 短中文标题（2-15字，无标点）
    (r'^关于[^，。！？]{1,10}$', 'about'),              # 关于XXX
    (r'^(喜欢的|讨厌的|害怕的)?(食物|事物|事情|人|动物|颜色|季节|天气|音乐|书籍|电影|地方|活动)$', 'preference'),
    (r'^[^，。！？；：、\w\d]{2,10}的(信|喜好|烦恼|抱负|理想)\d*[：:]?$', 'attribute'),
    (r'^[^，。！？；：、\w\d]{2,10}的信\d*[：:]$', 'letter'),
]


def is_section_header(line: str) -> Tuple[bool, str]:
    """判断一行是否为章节标题，返回 (是/否, 标题类别)"""
    line = line.strip()
    if not line or len(line) > 30:
        return False, ""

    for pattern, category in SECTION_PATTERNS:
        if re.match(pattern, line):
            return True, category
    return False, ""


def parse_document_structure(text: str) -> List[Dict]:
    """
    解析文档结构，返回分段列表。
    每个分段: {"header": str, "content": str, "category": str}
    """
    lines = text.strip().split('\n')
    sections: List[Dict] = []
    current_header = "概述"
    current_category = "基础信息"
    current_lines: List[str] = []

    for line in lines:
        stripped = line.strip()
        is_header, cat = is_section_header(stripped)

        if is_header and len(stripped) <= 15:
            # 遇到新标题：保存当前段，开始新段
            if current_lines:
                content = '\n'.join(current_lines).strip()
                if content:
                    sections.append({
                        "header": current_header,
                        "content": content,
                        "category": current_category,
                    })
            current_header = stripped
            current_category = cat if cat else "通用"
            current_lines = []
        else:
            current_lines.append(line)

    # 最后一段
    if current_lines:
        content = '\n'.join(current_lines).strip()
        if content:
            sections.append({
                "header": current_header,
                "content": content,
                "category": current_category,
            })

    return sections


def chunk_sections_to_parents(sections: List[Dict]) -> List[Dict]:
    """
    将解析出的章节进一步切分为父块。

    每个父块: {
        "text": str,
        "header": str,
        "category": str,
    }

    规则：
    - ≤ PARENT_SIZE 的段直接作为一个父块
    - > PARENT_SIZE 的段用 RecursiveCharacterTextSplitter 细分
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=PARENT_SIZE,
        chunk_overlap=PARENT_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )

    parents = []
    for section in sections:
        text = section["content"]
        if len(text) <= PARENT_SIZE:
            parents.append({
                "text": text,
                "header": section["header"],
                "category": section["category"],
            })
        else:
            sub_chunks = splitter.split_text(text)
            for sub in sub_chunks:
                sub = sub.strip()
                if sub:
                    parents.append({
                        "text": sub,
                        "header": section["header"],
                        "category": section["category"],
                    })
    return parents


def build_index(character_name: str):
    char_dir = CHARACTER_BASE / character_name
    txt_path = char_dir / "character.txt"
    chroma_path = char_dir / "chroma_db"
    bm25_path = char_dir / "bm25_index.pkl"

    if not txt_path.exists():
        print(f"❌ 角色文件不存在: {txt_path}")
        return

    # -------- 1. 读取原始文本 --------
    with open(txt_path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    print(f"📄 原始文本长度: {len(raw_text)} 字符")

    # -------- 2. 结构解析 --------
    sections = parse_document_structure(raw_text)
    print(f"📑 识别到 {len(sections)} 个章节")
    for i, sec in enumerate(sections[:8]):
        print(f"   {i+1}. [{sec['category']}] {sec['header']}: {len(sec['content'])} 字符")
    if len(sections) > 8:
        print(f"   ... 共 {len(sections)} 个章节")

    # -------- 3. 父块切分 --------
    parents = chunk_sections_to_parents(sections)
    print(f"✂️ 生成 {len(parents)} 个父块")

    # -------- 4. 子块切分（用于向量检索） --------
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_SIZE,
        chunk_overlap=CHILD_OVERLAP,
        separators=["。", "！", "？", "；", "，", " ", ""],
    )

    final_items = []  # [{text, parent_text, parent_idx, header, category}]
    for p_idx, parent in enumerate(parents):
        child_texts = child_splitter.split_text(parent["text"])
        for child_text in child_texts:
            child_text = child_text.strip()
            if child_text:
                final_items.append({
                    "text": child_text,
                    "parent_text": parent["text"],
                    "parent_idx": p_idx,
                    "header": parent["header"],
                    "category": parent["category"],
                })
    print(f"📦 共生成 {len(final_items)} 个子块")

    # -------- 5. 构建 BM25 索引（基于父块） --------
    parent_texts = [p["text"] for p in parents]
    bm25 = BM25Index()
    bm25.index(parent_texts)
    bm25.save(bm25_path)
    print(f"📇 BM25 索引已保存: {bm25_path} ({len(parent_texts)} 篇文档)")

    # -------- 6. 写入 ChromaDB --------
    if chroma_path.exists():
        shutil.rmtree(chroma_path)
        print(f"🗑️ 已删除旧向量库: {chroma_path}")

    embed_func = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-v4",
        api_base=base_url,
    )
    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.create_collection(
        name=f"{character_name}_knowledge",
        embedding_function=embed_func,
    )
    print(f"📦 已创建 collection: {character_name}_knowledge")

    batch_size = 10
    total = len(final_items)
    for i in range(0, total, batch_size):
        batch = final_items[i:i + batch_size]
        ids, documents, metadatas = [], [], []
        for j, item in enumerate(batch):
            uid = f"{character_name}_sub_{i + j:04d}"
            ids.append(uid)
            documents.append(item["text"])
            metadatas.append({
                "parent_text": item["parent_text"],
                "parent_idx": item["parent_idx"],
                "header": item["header"],
                "category": item["category"],
                "source": str(txt_path),
                "character": character_name,
            })
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        print(f"✅ 写入批次 {i // batch_size + 1}/{(total - 1) // batch_size + 1}")

    print(f"\n🎉 角色 [{character_name}] 的知识库构建完成！")
    print(f"   📂 向量库: {chroma_path}")
    print(f"   📇 BM25:   {bm25_path}")
    print(f"   📊 章节数: {len(sections)}")
    print(f"   📊 父块数: {len(parents)}")
    print(f"   📊 子块数: {total}")


# ---------- 交互选择 ----------
def select_character():
    if not CHARACTER_BASE.exists():
        print(f"❌ 角色目录不存在: {CHARACTER_BASE}")
        return None
    chars = [d.name for d in CHARACTER_BASE.iterdir() if d.is_dir() and (d / "character.txt").exists()]
    if not chars:
        print("⚠️ 未找到包含 character.txt 的角色目录。")
        return None
    print("📚 可用的角色列表：")
    for i, name in enumerate(chars, 1):
        print(f"  {i}. {name}")
    while True:
        choice = input(f"请输入角色编号 (1-{len(chars)}): ")
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(chars):
                return chars[idx]
        print("❌ 无效选择，请重新输入。")


if __name__ == "__main__":
    print("🚀 角色知识库构建工具（混合检索版）\n")
    print(f"   分块参数: 父块 {PARENT_SIZE} 字 / 子块 {CHILD_SIZE} 字")
    print(f"   索引类型: ChromaDB 向量 + BM25 关键词\n")
    character = select_character()
    if character:
        build_index(character)
    else:
        print("👋 退出程序。")
