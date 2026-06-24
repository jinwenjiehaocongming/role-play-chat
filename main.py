#
# """
# 主程序入口 - 命令行交互
# 支持用户选择历史会话或创建新会话
# """
#
# import asyncio
# from pathlib import Path
# from datetime import datetime
# import sys
#
# # 添加 src 到路径
# sys.path.insert(0, str(Path(__file__).parent))
#
# from src.graph import DialogueRunner, list_session_files, create_new_session_file
#
# async def main():
#     print("=" * 50)
#     print("🎭 角色扮演对话系统")
#     print("=" * 50)
#
#     # 获取用户ID
#     user_id = input("请输入你的用户ID (例如 393292228): ").strip()
#     if not user_id:
#         user_id = "guest_" + datetime.now().strftime("%Y%m%d%H%M%S")
#         print(f"使用临时用户ID: {user_id}")
#
#     # 角色选择（目前固定为 yangyang，可扩展）
#     role = "yangyang"
#     print(f"当前角色: {role}")
#
#     # 列出已有会话
#     session_files = list_session_files(user_id, role)
#
#     print("\n📂 历史会话列表:")
#     if session_files:
#         for idx, f in enumerate(session_files, 1):
#             # 从文件名提取时间
#             name = f.stem  # conversation_20250115_1430
#             # 获取文件大小和最后修改时间
#             mtime = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
#             print(f"  {idx}. {name} (修改时间: {mtime})")
#         print(f"  {len(session_files)+1}. 创建新会话")
#         choice = input(f"请选择 (1-{len(session_files)+1}): ").strip()
#         try:
#             idx = int(choice) - 1
#             if 0 <= idx < len(session_files):
#                 history_file = session_files[idx]
#                 print(f"✅ 加载会话: {history_file.name}")
#             else:
#                 # 创建新会话
#                 history_file = create_new_session_file(user_id, role)
#                 print(f"✅ 创建新会话: {history_file.name}")
#         except:
#             # 默认创建新会话
#             history_file = create_new_session_file(user_id, role)
#             print(f"✅ 创建新会话: {history_file.name}")
#     else:
#         print("  (无历史会话)")
#         history_file = create_new_session_file(user_id, role)
#         print(f"✅ 创建新会话: {history_file.name}")
#
#     # 创建对话运行器
#     runner = DialogueRunner(user_id, role, history_file)
#
#     # 对话循环
#     print("\n💬 开始对话（输入 'exit' 或 'quit' 退出）")
#     print("-" * 50)
#     while True:
#         try:
#             user_input = input("\n你: ").strip()
#             if not user_input:
#                 continue
#             if user_input.lower() in ["exit", "quit"]:
#                 print("👋 再见！")
#                 break
#
#             response = await runner.send_message(user_input)
#             print(f"\n{role}: {response}")
#         except KeyboardInterrupt:
#             print("\n👋 再见！")
#             break
#         except Exception as e:
#             print(f"❌ 发生错误: {e}")
#
# if __name__ == "__main__":
#     asyncio.run(main())

# main.py
# 角色扮演对话系统 - 完整后端服务

import json
import sys
import bcrypt
import jwt
from datetime import datetime, timedelta
from pathlib import Path
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import os

# ---------- 确保项目根目录在 sys.path 中（解决导入问题） ----------
# 如果 main.py 在项目根目录，这步不是必须的，但加上更稳妥
sys.path.insert(0, str(Path(__file__).parent))

# ---------- 导入你的 LangGraph Agent ----------
# 假设 graph.py 在 src/ 目录下
from src.graph import (
    DialogueRunner,
    list_session_files,
    create_new_session_file,
    ensure_user_role_dirs,
)

# ---------- 加载环境变量（API Keys 等） ----------
load_dotenv()

# ---------- FastAPI 初始化 ----------
app = FastAPI(
    title="角色扮演对话系统 API",
    description="支持用户注册登录、角色选择、历史会话管理",
    version="1.0.0"
)

# 允许前端跨域请求（非常重要！）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 开发环境允许所有来源，上线需改为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- 配置常量 ----------
SECRET_KEY = os.getenv("JWT_SECRET_KEY", "your-super-secret-key-change-me-in-production")
ALGORITHM = "HS256"
USER_DB_PATH = Path("users.json")
USER_DATA_ROOT = Path("user_data")
CHARACTER_DATA_ROOT = Path("character_data")

# 确保必要目录存在
USER_DATA_ROOT.mkdir(exist_ok=True)
CHARACTER_DATA_ROOT.mkdir(exist_ok=True)

# ---------- 会话缓存（内存） ----------
# 用于缓存 DialogueRunner 实例，避免每次请求都重新加载历史
# key: (username, session_id), value: DialogueRunner
runners_cache = {}


# ---------- Pydantic 请求/响应模型 ----------
class AuthRequest(BaseModel):
    username: str
    password: str


class MessageRequest(BaseModel):
    content: str


class NewSessionRequest(BaseModel):
    role: str  # 例如 "yangyang"


# ---------- 用户数据读写 ----------
def load_users():
    if not USER_DB_PATH.exists():
        return {}
    try:
        with open(USER_DB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return {}


def save_users(users):
    with open(USER_DB_PATH, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2, ensure_ascii=False)


# ---------- JWT 鉴权工具 ----------
def create_access_token(username: str):
    expire = datetime.utcnow() + timedelta(days=7)  # 7天有效期
    payload = {"sub": username, "exp": expire}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(token: str):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload.get("sub")
    except jwt.PyJWTError:
        return None


# HTTP Bearer 安全依赖
security = HTTPBearer()


async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    username = verify_token(credentials.credentials)
    if not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效或过期的令牌",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return username


# ---------- 1. 用户注册 ----------
@app.post("/register")
async def register(req: AuthRequest):
    users = load_users()
    if req.username in users:
        raise HTTPException(status_code=400, detail="用户名已存在")

    # 加密密码
    hashed = bcrypt.hashpw(req.password.encode(), bcrypt.gensalt()).decode()
    users[req.username] = {
        "password_hash": hashed,
        "created_at": datetime.now().isoformat()
    }
    save_users(users)

    # 创建用户数据目录（user_data/{username}/）
    (USER_DATA_ROOT / req.username).mkdir(parents=True, exist_ok=True)

    return {"msg": "注册成功"}


# ---------- 2. 用户登录 ----------
@app.post("/login")
async def login(req: AuthRequest):
    users = load_users()
    user = users.get(req.username)
    if not user:
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    # 验证密码
    if not bcrypt.checkpw(req.password.encode(), user["password_hash"].encode()):
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    token = create_access_token(req.username)
    return {"access_token": token, "token_type": "bearer"}


# ---------- 3. 获取角色列表 ----------
@app.get("/roles")
async def get_roles(current_user: str = Depends(get_current_user)):
    """返回所有可用的角色名（读取 character_data 下的子目录）"""
    if not CHARACTER_DATA_ROOT.exists():
        return []
    roles = [d.name for d in CHARACTER_DATA_ROOT.iterdir() if d.is_dir()]
    return roles


# ---------- 4. 获取历史会话列表 ----------
@app.get("/sessions")
async def get_sessions(
        role: str,
        current_user: str = Depends(get_current_user)
):
    """列出该用户该角色下的所有历史会话文件"""
    files = list_session_files(current_user, role)
    sessions = []
    for f in files:
        # 统计消息数量（行数）
        try:
            with open(f, "r", encoding="utf-8") as fp:
                msg_count = sum(1 for _ in fp)
        except:
            msg_count = 0

        sessions.append({
            "session_id": f.stem,  # 文件名不带扩展名
            "created_at": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
            "message_count": msg_count
        })
    # 按时间倒序（最新的在前）
    sessions.sort(key=lambda x: x["created_at"], reverse=True)
    return sessions


# ---------- 5. 创建新会话 ----------
@app.post("/session/new")
async def create_session(
        req: NewSessionRequest,
        current_user: str = Depends(get_current_user)
):
    """生成一个新的对话记录文件，并初始化 Runner"""
    # 确保用户角色目录存在
    ensure_user_role_dirs(current_user, req.role)

    # 创建新的会话文件（带时间戳）
    history_file = create_new_session_file(current_user, req.role)
    session_id = history_file.stem  # 例如 conversation_20260620_1500

    # 实例化 Runner 并放入缓存
    runner = DialogueRunner(current_user, req.role, history_file)
    runners_cache[(current_user, session_id)] = runner

    return {
        "session_id": session_id,
        "role": req.role,
        "message": "新会话创建成功"
    }


# ---------- 6. 获取会话历史消息 ----------
@app.get("/session/{session_id}/messages")
async def get_session_messages(
        session_id: str,
        role: str,  # 通过 query 参数传入，如 ?role=yangyang
        current_user: str = Depends(get_current_user)
):
    """加载指定会话的所有聊天记录（用于前端展示历史）"""
    history_dir = USER_DATA_ROOT / current_user / role / "history"
    history_file = history_dir / f"{session_id}.jsonl"

    if not history_file.exists():
        raise HTTPException(status_code=404, detail="会话文件不存在")

    messages = []
    with open(history_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                messages.append({
                    "role": data.get("role"),  # "human" 或 "ai"
                    "content": data.get("content"),
                    "timestamp": data.get("timestamp")
                })
            except:
                continue
    return messages


# ---------- 7. 发送消息（核心对话接口） ----------
@app.post("/session/{session_id}/message")
async def send_message(
        session_id: str,
        req: MessageRequest,
        role: str,  # 通过 query 传入，如 ?role=yangyang
        current_user: str = Depends(get_current_user)
):
    """发送用户消息，获取 AI 回复"""
    # 1. 检查缓存中是否有 Runner
    cache_key = (current_user, session_id)
    runner = runners_cache.get(cache_key)

    # 2. 如果缓存没有，尝试从文件加载（例如重启服务器后）
    if runner is None:
        history_file = USER_DATA_ROOT / current_user / role / "history" / f"{session_id}.jsonl"
        if not history_file.exists():
            raise HTTPException(status_code=404, detail="会话不存在")
        # 重新构建 Runner
        runner = DialogueRunner(current_user, role, history_file)
        runners_cache[cache_key] = runner

    # 3. 调用 Agent 处理消息
    try:
        reply = await runner.send_message(req.content)
        return {"reply": reply}
    except Exception as e:
        print(f"❌ Agent 处理出错: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"智能体回复失败: {str(e)}")


# ---------- 健康检查（可选） ----------
@app.get("/")
async def root():
    return {"message": "角色扮演对话系统已启动", "status": "running"}


# ---------- 如果你想把前端静态文件也挂载，取消注释下面这行 ----------
from fastapi.staticfiles import StaticFiles
app.mount("/static", StaticFiles(directory="static"), name="static")

app.mount("/picture", StaticFiles(directory="picture"), name="picture")

# ---------- 启动脚本（直接用 uvicorn 启动，这行不必须） ----------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)