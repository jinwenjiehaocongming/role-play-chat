# 🎭 角色扮演对话系统

基于 LangGraph + 混合 RAG 的智能角色扮演对话系统，支持多角色切换、长对话记忆、知识库检索增强生成。

**在线体验**：https://你的服务.onrender.com/static/index.html

## ✨ 核心特性

- **混合检索（Hybrid RAG）**：向量语义检索 + BM25 关键词检索，通过加权 RRF 融合，兼顾语义理解和精确匹配
- **智能查询路由**：自动分类用户意图（闲聊/事实查询/工具调用），闲聊跳过检索直连，节省延迟和 token
- **查询改写**：口语化表达自动展开为多角度检索短语，提升召回率
- **对话压缩**：长对话自动摘要压缩，突破上下文窗口限制
- **用户记忆系统**：自动筛选并持久化重要信息，跨会话保留用户偏好和背景
- **多角色支持**：可扩展的角色知识库，每个角色独立 prompt 和向量索引
- **工具调用**：支持 Function Calling（天气查询、网页搜索等）

## 🏗️ 架构

```
用户输入
  ↓
🧭 Query Router ──→ chat/tool? → 跳过检索
  │                   
  └→ fact? → ✏️ Query Rewriter → 🔍 混合检索（向量 + BM25 + RRF）
                                        ↓
                                   🤖 Agent ←── ⚙️ 工具执行
                                        ↓
                                   角色扮演回复
```

### 技术栈

| 层 | 技术 |
|------|------|
| Agent 引擎 | LangGraph（图编排） |
| LLM | 阿里云 DashScope qwen-turbo |
| Embedding | text-embedding-v4 |
| 向量数据库 | ChromaDB（持久化） |
| 关键词检索 | 自研 BM25（中文 bigram + IDF²） |
| 后端框架 | FastAPI + Uvicorn |
| 认证 | JWT + bcrypt |
| 前端 | 原生 HTML/CSS/JS（零依赖） |

## 🚀 本地运行

```bash
# 1. 克隆仓库
git clone https://github.com/你的用户名/roleplay-chat.git
cd roleplay-chat

# 2. 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置环境变量（创建 .env 文件）
echo 'DASHSCOPE_API_KEY=sk-你的key' > .env
echo 'DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1' >> .env
echo 'JWT_SECRET_KEY=随便写一串乱码' >> .env

# 5. 构建角色知识库索引
python scripts/build_character_index.py

# 6. 启动服务
uvicorn main:app --reload --host 0.0.0.0 --port 8001

# 7. 打开浏览器
# http://127.0.0.1:8001/static/index.html
```

## 📂 项目结构

```
├── main.py                          # FastAPI 后端入口
├── requirements.txt                 # Python 依赖
├── .env                             # 环境变量（不提交）
├── src/
│   ├── graph.py                     # LangGraph Agent 定义
│   └── retrieval.py                 # 混合检索模块（BM25 + HybridRetriever）
├── scripts/
│   ├── build_character_index.py     # 角色知识库索引构建
│   ├── build_prompt_from_txt.py     # 从资料生成角色 prompt
│   └── build_tool_index.py          # 工具索引构建
├── tools/
│   ├── __init__.py                  # 工具注册
│   ├── search.py                    # 网页搜索工具
│   └── weather.py                   # 天气查询工具
├── character_data/                  # 角色资料目录
│   └── {角色名}/
│       ├── character.txt            # 原始设定文本
│       ├── prompt.txt               # 角色扮演提示词
│       ├── chroma_db/               # 向量索引
│       └── bm25_index.pkl           # BM25 索引
├── user_data/                       # 用户数据（记忆 + 历史记录）
├── static/                          # 前端静态文件
│   └── index.html                   # 聊天界面
└── picture/                         # 角色头像和背景图
```

## 🔧 添加新角色

1. 在 `character_data/` 下创建角色目录，放入 `character.txt`（角色设定文本）
2. 运行 `python scripts/build_prompt_from_txt.py` 生成角色 prompt
3. 运行 `python scripts/build_character_index.py` 构建检索索引
4. 在 `character_data/{角色名}/picture/` 下放入 `avatar.png` 和 `background.jpg`

## 📋 检索模式说明

| 模式 | 说明 | 适用场景 |
|------|------|----------|
| 纯向量 | 仅用 Embedding 语义匹配 | 模糊语义查询 |
| 混合检索 | 向量 + BM25 + 加权 RRF | **生产推荐**，兼顾语义和关键词 |
| 混合+重排 | 混合检索后 LLM 二次打分 | 高精度场景 |

## 📝 License

MIT
