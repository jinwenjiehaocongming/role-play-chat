import os
import re
import json
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional, TypedDict
from datetime import datetime
import uuid

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

from tools import ALL_TOOLS, TOOLS_MAP

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from src.retrieval import HybridRetriever, BM25Index

from dotenv import load_dotenv
load_dotenv()


# ============================================================================
#  配置
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
USER_DATA_DIR = PROJECT_ROOT / "user_data"
CHARACTER_DATA_DIR = PROJECT_ROOT / "character_data"

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
if not api_key:
    raise ValueError("请设置 DASHSCOPE_API_KEY")

llm = ChatOpenAI(
    model="qwen-turbo",
    api_key=api_key,
    base_url=base_url,
    temperature=0.1,
)
llm_with_tools = llm.bind_tools(ALL_TOOLS)

# ---- 参数 ----
COMPRESSION_THRESHOLD = 16   # 超过此消息数触发压缩

# ============================================================================
#  检索器缓存
# ============================================================================
_knowledge_retrievers: Dict[str, HybridRetriever] = {}

def get_knowledge_retriever(role: str) -> Optional[HybridRetriever]:
    if role in _knowledge_retrievers:
        return _knowledge_retrievers[role]

    chroma_path = CHARACTER_DATA_DIR / role / "chroma_db"
    bm25_path = CHARACTER_DATA_DIR / role / "bm25_index.pkl"

    if not chroma_path.exists():
        print(f"⚠️ 角色 [{role}] 向量库不存在: {chroma_path}")
        return None
    if not bm25_path.exists():
        print(f"⚠️ 角色 [{role}] BM25 索引不存在，回退纯向量模式")
        bm25 = None
    else:
        bm25 = BM25Index.load(bm25_path)

    embed_func = get_embedding_function()
    client = get_chroma_client(chroma_path)
    try:
        collection = client.get_collection(f"{role}_knowledge", embedding_function=embed_func)
    except Exception:
        print(f"⚠️ 无法获取 collection: {role}_knowledge")
        return None

    if bm25 is None:
        bm25 = BM25Index()
        bm25.index([])

    retriever = HybridRetriever(
        llm=llm, embed_func=embed_func,
        collection=collection, bm25_index=bm25,
    )
    _knowledge_retrievers[role] = retriever
    print(f"✅ 角色 [{role}] 混合检索器已初始化")
    return retriever


# ============================================================================
#  Agent 状态
# ============================================================================
class AgentState(TypedDict):
    messages: List[Any]
    user_id: str
    role: str
    knowledge_chunks: Optional[List[str]]
    memory_chunks: Optional[List[str]]
    # ---- 新增字段 ----
    query_type: str              # "chat" | "fact" | "tool"
    rewritten_query: str         # 改写后的检索查询
    critique_count: int          # 反思修正计数


# ============================================================================
#  辅助函数（保持原有）
# ============================================================================
def ensure_user_role_dirs(user_id: str, role: str) -> dict:
    base_dir = USER_DATA_DIR / user_id / role
    history_dir = base_dir / "history"
    chroma_dir = base_dir / "chroma"
    base_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return {"base": base_dir, "history_dir": history_dir, "chroma_dir": chroma_dir}

def load_history(history_file: Path) -> List[Any]:
    messages = []
    if not history_file.exists():
        return messages
    with open(history_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                role = data.get("role")
                content = data.get("content")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
            except json.JSONDecodeError:
                continue
    return messages

def save_history(history_file: Path, messages: List[Any]):
    with open(history_file, "a", encoding="utf-8") as f:
        for msg in messages:
            if msg.type in ("human", "ai"):
                line = json.dumps({
                    "role": msg.type,
                    "content": msg.content,
                    "timestamp": datetime.now().isoformat()
                }, ensure_ascii=False)
                f.write(line + "\n")

def get_chroma_client(path: Path):
    return chromadb.PersistentClient(path=str(path))

def get_embedding_function():
    return OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-v4",
        api_base=base_url,
    )

def list_session_files(user_id: str, role: str) -> List[Path]:
    history_dir = USER_DATA_DIR / user_id / role / "history"
    if not history_dir.exists():
        return []
    files = sorted(history_dir.glob("conversation_*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)
    return files

def create_new_session_file(user_id: str, role: str) -> Path:
    history_dir = USER_DATA_DIR / user_id / role / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return history_dir / f"conversation_{timestamp}.jsonl"


# ============================================================================
#  异步记忆存储（保持不变）
# ============================================================================
async def store_memory_if_valuable(user_id: str, role: str, user_input: str, memory_collection):
    if len(user_input.strip()) < 10:
        return
    prompt = f"""
你是一个记忆筛选器。判断以下用户输入是否包含值得长期记忆的信息。
值得记忆的信息包括：用户的个人背景、偏好、重要事件、计划、情感表达等。
如果值得，请提取关键事实，以简洁的中文陈述句输出（不要超过50字）。
如果不值得，直接输出 "NO"。

用户输入：{user_input}
"""
    try:
        response = await llm.ainvoke([("human", prompt)])
        result = response.content.strip()
        if result and result != "NO" and len(result) > 5:
            embedding_func = get_embedding_function()
            client = get_chroma_client(path=USER_DATA_DIR / user_id / role / "chroma")
            collection = client.get_or_create_collection(
                name="user_memory", embedding_function=embedding_func
            )
            doc_id = f"mem_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"
            collection.add(
                ids=[doc_id], documents=[result],
                metadatas=[{
                    "user_id": user_id, "role": role,
                    "timestamp": datetime.now().isoformat(),
                    "source_input": user_input[:100],
                }]
            )
            print(f"✅ 记忆已存储: {result}")
    except Exception as e:
        print(f"⚠️ 记忆存储失败: {e}")


# ============================================================================
#  ⭐ 优化1: Query Router — 分类查询类型，决定是否走 RAG
# ============================================================================
QUERY_ROUTER_PROMPT = """你是一个查询分类器。将用户消息分为三类：
- chat: 日常寒暄、感谢、告别、情感倾诉、闲聊（不需要知识库或工具）
- fact: 询问角色信息、背景故事、设定、能力、喜好等（需要检索知识库）
- tool: 需要查询外部信息，如天气、实时搜索等（需要调用工具）

只输出一个词：chat、fact 或 tool。不要输出任何其他内容。

用户消息：{query}"""


async def query_router(state: AgentState) -> dict:
    query = state["messages"][-1].content
    print(f"\n🧭 [路由] 分类查询: {query[:50]}...")

    try:
        response = await llm.ainvoke([
            ("human", QUERY_ROUTER_PROMPT.format(query=query))
        ])
        qtype = response.content.strip().lower()
        if qtype not in ("chat", "fact", "tool"):
            qtype = "fact"
    except Exception:
        qtype = "fact"

    print(f"   📍 类型: {qtype}")
    return {"query_type": qtype, "critique_count": 0}


def route_after_classifier(state: AgentState) -> str:
    qtype = state.get("query_type", "fact")
    if qtype == "fact":
        print("➡️ 路由: 查询改写 → 检索 → Agent")
        return "query_rewriter"
    else:
        print(f"➡️ 路由: 跳过检索，直接 Agent ({qtype})")
        return "agent"


# ============================================================================
#  ⭐ 优化2: Query Rewriter — 口语转检索友好查询
# ============================================================================
REWRITER_PROMPT = """将用户口语化的查询，改写为更适合知识库检索的形式。
输出2-3个关键词或短语，用换行分隔。每行尽量简短（10字以内），覆盖不同角度。

角色名：{role}

用户查询：{query}

检索短语："""


async def query_rewriter(state: AgentState) -> dict:
    query = state["messages"][-1].content
    role = state["role"]
    print(f"\n✏️ [改写] 原始查询: {query[:50]}...")

    try:
        response = await llm.ainvoke([
            ("human", REWRITER_PROMPT.format(role=role, query=query))
        ])
        rewritten = response.content.strip()
    except Exception:
        rewritten = query

    # 合并原始查询和改写查询，保证召回
    combined = f"{query}\n{rewritten}"
    print(f"   ✅ 改写结果: {rewritten[:80].replace(chr(10), ' | ')}")
    return {"rewritten_query": combined}


# ============================================================================
#  ⭐ 优化3: Context Retriever — 混合检索 + 记忆库混合升级
# ============================================================================
async def context_retriever(state: AgentState) -> dict:
    role = state["role"]
    user_id = state["user_id"]
    raw_query = state["messages"][-1].content if state["messages"] else ""
    # 使用改写后的查询（如果有）
    rewritten = state.get("rewritten_query", "")
    query = rewritten if rewritten else raw_query

    print(f"\n🔍 [检索] 查询: {query[:50].replace(chr(10), ' | ')}...")
    print(f"   👤 用户: {user_id}, 角色: {role}")

    knowledge_chunks: List[str] = []
    memory_chunks: List[str] = []

    # ---- 1. 角色知识库（混合检索） ----
    retriever = get_knowledge_retriever(role)
    if retriever is not None:
        try:
            result = await retriever.retrieve(
                query, top_k=3, use_bm25=True, use_rerank=False,
            )
            knowledge_chunks = result["parent_texts"]
            print(f"   🔀 知识库检索: {result['mode']}")
        except Exception as e:
            print(f"⚠️ 角色知识库检索失败: {e}")

    # ---- 2. 用户记忆（混合检索升级） ----
    embed_func = get_embedding_function()
    user_memory_path = USER_DATA_DIR / user_id / role / "chroma"
    if user_memory_path.exists():
        try:
            client = get_chroma_client(user_memory_path)
            collection = client.get_collection("user_memory", embedding_function=embed_func)

            # 先获取所有记忆文档用于构建 BM25
            all_docs = collection.get(include=["documents"])
            all_texts = all_docs.get("documents", []) if all_docs else []

            if all_texts:
                # 构建临时 BM25 索引
                mem_bm25 = BM25Index()
                mem_bm25.index(all_texts)

                # 构建临时 HybridRetriever
                mem_retriever = HybridRetriever(
                    llm=llm, embed_func=embed_func,
                    collection=collection, bm25_index=mem_bm25,
                )
                mem_result = await mem_retriever.retrieve(
                    query, top_k=3, use_bm25=True, use_rerank=False,
                )
                memory_chunks = mem_result["parent_texts"]
                print(f"   🧠 记忆检索: {mem_result['mode']} (共{len(all_texts)}条记忆)")
            else:
                print("   🧠 用户暂无记忆")
        except Exception as e:
            # 回退到纯向量
            print(f"⚠️ 记忆混合检索失败 ({e})，回退纯向量")
            try:
                client = get_chroma_client(user_memory_path)
                collection = client.get_collection("user_memory", embedding_function=embed_func)
                results = collection.query(query_texts=[raw_query], n_results=3)
                memory_chunks = results['documents'][0] if results['documents'] else []
            except Exception:
                pass

    print(f"📚 角色知识库命中 {len(knowledge_chunks)} 条")
    print(f"🧠 用户记忆命中 {len(memory_chunks)} 条")
    return {
        "knowledge_chunks": knowledge_chunks,
        "memory_chunks": memory_chunks,
    }


# ============================================================================
#  ⭐ 优化4: 对话压缩 — 长对话自动摘要
# ============================================================================
COMPRESS_PROMPT = """将以下对话历史压缩为一段简短的摘要（不超过150字）。
保留关键信息：用户提到的重要事实、偏好、事件，以及角色的重要回应。

对话历史：
{history}

摘要："""


def compress_conversation(messages: List[Any]) -> List[Any]:
    """
    如果消息数超过阈值，将前半部分压缩为摘要 SystemMessage。
    """
    # 只计数 human 和 ai 消息
    chat_msgs = [m for m in messages if m.type in ("human", "ai")]
    if len(chat_msgs) <= COMPRESSION_THRESHOLD:
        return messages  # 无需压缩

    print(f"   📦 对话压缩触发: {len(chat_msgs)} 条 → 压缩前 {len(chat_msgs) // 2} 条")

    # 取前 2/3 进行压缩，保留最近 1/3
    split_point = len(chat_msgs) * 2 // 3
    old_part = chat_msgs[:split_point]
    recent_part = chat_msgs[split_point:]

    # 格式化旧对话
    history_text = "\n".join(
        f"{'用户' if m.type == 'human' else '角色'}: {m.content[:100]}"
        for m in old_part
    )

    try:
        response = llm.invoke([("human", COMPRESS_PROMPT.format(history=history_text))])
        summary = response.content.strip()
    except Exception as e:
        print(f"   ⚠️ 压缩失败: {e}")
        return messages

    # 找到原始 system message（角色设定）
    original_system = None
    for m in messages:
        if m.type == "system":
            original_system = m
            break

    # 构建新的 system message：角色设定 + 对话摘要
    if original_system:
        new_system = SystemMessage(
            content=original_system.content
            + f"\n\n【早期对话摘要（共 {len(old_part)} 轮）】\n{summary}\n---\n以下是最近的对话："
        )
    else:
        new_system = SystemMessage(content=f"【对话摘要】{summary}")

    # 新消息列表：压缩后的 system + 最近对话（+ 保留原始 messages 中的其他类型如 tool）
    result = [new_system]
    # 找到 recent_part 第一个消息在原列表中的位置，之后的所有消息都保留
    if recent_part:
        first_recent = recent_part[0]
        found = False
        for m in messages:
            if m is first_recent:
                found = True
            if found and m.type != "system":
                result.append(m)

    print(f"   ✅ 压缩完成: {len(result) - 1} 条保留 + 摘要")
    return result


# ============================================================================
#  Agent 节点（内置压缩）
# ============================================================================
def agent_node(state: AgentState):
    messages = state["messages"]
    knowledge = state.get("knowledge_chunks", [])
    memories = state.get("memory_chunks", [])
    role = state["role"]
    query_type = state.get("query_type", "fact")

    print(f"\n🤖 [Agent] 消息数: {len(messages)}, 类型: {query_type}")

    # ---- 对话压缩 ----
    messages = compress_conversation(messages)

    # ---- 构建 System Prompt（角色人设必然写入） ----
    prompt_file = CHARACTER_DATA_DIR / role / "prompt.txt"
    if prompt_file.exists():
        with open(prompt_file, "r", encoding="utf-8") as f:
            role_prompt = f.read()
    else:
        role_prompt = f"你是角色 {role}，请根据上下文友好地回答用户的问题。"

    # 从现有消息中提取压缩摘要（如果有），避免重复叠加角色 prompt
    existing_summary = ""
    if messages and messages[0].type == "system":
        old_system = messages[0].content
        # 角色 prompt 可能在压缩时被合并进 system 了，检查是否已包含
        if role_prompt[:30] in old_system:
            # 已包含角色 prompt，只提取摘要部分
            if "【早期对话摘要" in old_system:
                idx = old_system.index("【早期对话摘要")
                existing_summary = old_system[idx:] + "\n\n"
        else:
            # 不包含角色 prompt，可能是压缩产生的纯摘要
            if "【早期对话摘要" in old_system or "【对话摘要】" in old_system:
                existing_summary = old_system + "\n\n"

    system_content = role_prompt + "\n\n"
    if existing_summary:
        system_content += existing_summary
    if knowledge:
        system_content += "【角色知识库参考】\n" + "\n".join(knowledge) + "\n\n"
    if memories:
        system_content += "【用户记忆参考】\n" + "\n".join(memories) + "\n\n"

    if query_type == "chat":
        system_content += "用户正在进行日常对话。保持角色人设，给予温暖、自然的回应。\n\n"
    elif query_type == "fact":
        system_content += "用户正在询问与角色相关的事实信息。请根据知识库参考和角色设定，给出准确、详细的回答。\n\n"

    system_content += "请根据以上信息，结合对话历史和工具结果，给出最终回答。"
    system_content += "\n\n【重要】请用纯文本回复，不要使用任何 XML、HTML 或特殊格式标记。直接说出你要说的话。"

    # 构建新消息列表：system 只放我们构建的内容，不放旧的 system
    new_messages = [SystemMessage(content=system_content)]
    # 保留对话历史（跳过旧 system，跳过修正提示）
    for m in messages:
        if m.type == "system":
            continue  # 旧 system 已经通过 existing_summary 吸收了
        if m.type == "human" and "【系统修正提示】" in str(m.content):
            continue  # 修正提示是给 Agent 看的，不要重复发
        new_messages.append(m)

    print(f"📤 调用 LLM (消息数: {len(new_messages)})")
    response = llm_with_tools.invoke(new_messages)

    if response.content:
        response.content = re.sub(r'<[^>]+>', '', response.content)

    if response.content:
        print(f"💬 LLM 回复: {response.content[:100]}...")
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f"🔧 请求调用工具: {[tc['name'] for tc in response.tool_calls]}")
    else:
        print("✅ 无工具调用")

    return {"messages": state["messages"] + [response]}


# ============================================================================
#  Tool Executor（保持不变）
# ============================================================================
async def tool_executor_node(state: AgentState):
    last_msg = state["messages"][-1]
    tool_calls = last_msg.tool_calls
    if not tool_calls:
        return {"messages": state["messages"]}

    print(f"\n⚙️ [工具] 并行执行 {len(tool_calls)} 个工具")

    async def run_tool(tc):
        tool_name = tc['name']
        tool_args = tc['args']
        tool_func = TOOLS_MAP.get(tool_name)
        if tool_func:
            result = await asyncio.to_thread(tool_func.invoke, tool_args)
        else:
            result = f"未知工具：{tool_name}"
        return ToolMessage(content=str(result), tool_call_id=tc['id'])

    tool_messages = await asyncio.gather(*(run_tool(tc) for tc in tool_calls))
    for msg in tool_messages:
        print(f"   ✅ {msg.name} 返回: {msg.content[:80]}...")
    return {"messages": state["messages"] + list(tool_messages)}


def agent_router(state: AgentState) -> str:
    """Agent 之后的统一路由"""
    last_msg = state["messages"][-1]
    if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
        print("➡️ 路由: 工具执行")
        return "tool_executor"
    else:
        print("➡️ 路由: 结束")
        return END


# ============================================================================
#  Graph 构建
# ============================================================================
def build_graph(user_id: str, role: str, history_file: Optional[Path] = None):
    dirs = ensure_user_role_dirs(user_id, role)
    if history_file is None:
        history_file = dirs["history_dir"] / "conversation.jsonl"
    messages = load_history(history_file)
    print(f"📂 加载历史记录: {len(messages)} 条 (来自 {history_file.name})")

    builder = StateGraph(AgentState)

    # 注册所有节点
    builder.add_node("query_router", query_router)
    builder.add_node("query_rewriter", query_rewriter)
    builder.add_node("context_retriever", context_retriever)
    builder.add_node("agent", agent_node)
    builder.add_node("tool_executor", tool_executor_node)
    # 设置入口
    builder.set_entry_point("query_router")

    # ---- 路由边 ----
    # query_router → query_rewriter (fact) 或 agent (chat/tool)
    builder.add_conditional_edges("query_router", route_after_classifier, {
        "query_rewriter": "query_rewriter",
        "agent": "agent",
    })

    # query_rewriter → context_retriever → agent
    builder.add_edge("query_rewriter", "context_retriever")
    builder.add_edge("context_retriever", "agent")

    # agent → tool_executor (有工具调用) 或 END (无工具)
    builder.add_conditional_edges("agent", agent_router, {
        "tool_executor": "tool_executor",
        END: END,
    })

    # tool_executor → agent（工具结果喂回 agent）
    builder.add_edge("tool_executor", "agent")

    app = builder.compile()
    return {
        "app": app,
        "history_file": history_file,
        "memory_chroma_dir": dirs["chroma_dir"],
        "initial_messages": messages,
    }


# ============================================================================
#  DialogueRunner（保持不变）
# ============================================================================
class DialogueRunner:
    def __init__(self, user_id: str, role: str, history_file: Optional[Path] = None):
        self.user_id = user_id
        self.role = role
        print(f"\n🎭 创建对话运行器 - 用户: {user_id}, 角色: {role}")
        self.graph_info = build_graph(user_id, role, history_file)
        self.app = self.graph_info["app"]
        self.history_file = self.graph_info["history_file"]
        self.messages = self.graph_info["initial_messages"]
        self.memory_collection = None

    def _get_memory_collection(self):
        if self.memory_collection is None:
            chroma_path = self.graph_info["memory_chroma_dir"]
            client = get_chroma_client(chroma_path)
            embed_func = get_embedding_function()
            self.memory_collection = client.get_or_create_collection(
                name="user_memory", embedding_function=embed_func
            )
            print(f"📦 用户记忆库已初始化: {chroma_path}")
        return self.memory_collection

    async def send_message(self, user_input: str) -> str:
        print(f"\n📨 收到用户输入: {user_input[:50]}...")

        # 异步记忆存储
        asyncio.create_task(
            store_memory_if_valuable(
                self.user_id, self.role, user_input,
                self._get_memory_collection()
            )
        )
        print("⏳ 记忆存储任务已提交（后台运行）")

        # 准备状态
        initial_messages = self.messages.copy()
        initial_messages.append(HumanMessage(content=user_input))

        state = {
            "messages": initial_messages,
            "user_id": self.user_id,
            "role": self.role,
            "knowledge_chunks": None,
            "memory_chunks": None,
            "query_type": "fact",
            "rewritten_query": "",
            "critique_count": 0,
        }

        print("⚙️ 开始运行 LangGraph 图...")
        accumulated_state = state.copy()
        async for chunk in self.app.astream(state):
            node_name = list(chunk.keys())[0]
            update = chunk[node_name]
            print(f"📦 节点: {node_name}")
            accumulated_state.update(update)

        final_state = accumulated_state
        print("✅ 图执行完成")

        final_messages = final_state.get("messages", [])
        if not final_messages:
            return "抱歉，我没有得到有效的回答。"

        final_ai_msg = None
        for msg in reversed(final_messages):
            if msg.type == "ai":
                final_ai_msg = msg
                break

        if final_ai_msg:
            self.messages.append(HumanMessage(content=user_input))
            self.messages.append(final_ai_msg)
            save_history(self.history_file, [HumanMessage(content=user_input), final_ai_msg])
            return final_ai_msg.content
        else:
            print("⚠️ 警告：未找到 AI 回复。最后 3 条消息类型:")
            for msg in final_messages[-3:]:
                print(f"   - {msg.type}")
            return "抱歉，我没有得到有效的回答。"
