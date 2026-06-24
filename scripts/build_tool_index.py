# scripts/build_tool_index.py
import os
import sys
import shutil
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import chromadb
# 导入 chromadb 自带的 OpenAI 兼容函数
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from tools import ALL_TOOLS
from dotenv import load_dotenv

# load_dotenv()
load_dotenv(project_root / ".env")


def build_tool_index():
    # ---------- 1. 使用阿里云百炼的 Embedding 模型 ----------
    embed_func = OpenAIEmbeddingFunction(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        model_name="text-embedding-v4",  # 使用最新的 v4 模型
        # 使用兼容 OpenAI 的接口地址（北京地域）[reference:4]
        api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    chroma_path = os.getenv("CHROMA_PATH", str(project_root / "chroma_data"))

    if os.path.exists(chroma_path):
        shutil.rmtree(chroma_path)
        print(f"🗑️ 已删除旧的目录: {chroma_path}")

    client = chromadb.PersistentClient(path=chroma_path)
    collection = client.create_collection(
        name="tool_registry",
        embedding_function=embed_func
    )
    print("📦 已创建新的 collection: tool_registry")

    # ---------- 2. 批量添加工具 ----------
    batch_size = 10
    total = len(ALL_TOOLS)
    print(f"📦 共发现 {total} 个工具，开始分批索引...")

    for i in range(0, total, batch_size):
        batch = ALL_TOOLS[i:i + batch_size]
        ids, documents, metadatas = [], [], []

        for tool in batch:
            doc_text = f"""
            Tool Name: {tool.name}
            Description: {tool.description}
            Parameters: {tool.args}
            """
            ids.append(tool.name)
            documents.append(doc_text)
            metadatas.append({"tool_name": tool.name})

        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        print(f"✅ 批次 {i // batch_size + 1} 完成: {', '.join(ids)}")

    print(f"🎉 全部 {total} 个工具已成功存入 Chroma (路径: {chroma_path})")


if __name__ == "__main__":
    build_tool_index()