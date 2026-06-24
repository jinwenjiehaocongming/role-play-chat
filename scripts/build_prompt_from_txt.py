#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从 character.txt 生成 prompt.txt
LLM 自由发挥，写出能让另一个 AI 完美模仿角色的提示词
"""

import os
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv(project_root / ".env")

# ---------- 配置 ----------
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
if not api_key:
    raise ValueError("请设置 DASHSCOPE_API_KEY")

llm = ChatOpenAI(
    model="qwen-max",
    api_key=api_key,
    base_url=base_url,
    temperature=1,
)

CHARACTER_BASE = project_root / "character_data"


# ---------- 选择角色 ----------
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
        choice = input(f"请输入角色编号 (1-{len(chars)})：")
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(chars):
                return chars[idx]
        print("❌ 无效选择，请重新输入。")


# ---------- 生成 prompt ----------
def generate_prompt(txt_content: str, role_name: str) -> str:
    prompt = f"""
你是专业的角色扮演提示词撰写专家。

请根据以下关于角色「{role_name}」的信息，撰写一份高质量的角色扮演提示词。

要求：
- 这份提示词能让另一个 AI 完美地模仿这个角色进行对话
- 用自然流畅的中文书写，像在向演员描述角色一样
- 涵盖角色的身份、性格、说话风格、背景、信念、行为方式等
- 保持原文中的精彩细节和生动表述
- 不要使用任何格式标记或结构标题，直接用段落叙述

角色信息：
{txt_content}
"""
    response = llm.invoke([("human", prompt)])
    content = response.content.strip()

    # 末尾追加工具调用指引
    content += "\n\n你可以通过工具的查询结果告诉对方想知道的事情。"
    content += "\n请你根据以上设定，人物相关背景，工具查询结果以及历史记录，开始与对方的对话。"

    return content


# ---------- 主流程 ----------
def build_prompt(character_name: str, force: bool = False):
    char_dir = CHARACTER_BASE / character_name
    txt_path = char_dir / "character.txt"
    prompt_path = char_dir / "prompt.txt"

    if not txt_path.exists():
        print(f"❌ 角色文件不存在: {txt_path}")
        return

    if prompt_path.exists() and not force:
        overwrite = input(f"⚠️ {prompt_path} 已存在，是否覆盖？(y/n): ")
        if overwrite.lower() != 'y':
            print("⏭️ 跳过生成。")
            return

    print(f"📄 读取角色资料: {txt_path}")
    with open(txt_path, "r", encoding="utf-8") as f:
        content = f.read()

    print("🧠 正在生成 prompt.txt...")
    prompt_text = generate_prompt(content, character_name)

    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write(prompt_text)

    print(f"✅ 已生成: {prompt_path}")


# ---------- 入口 ----------
if __name__ == "__main__":
    print("🚀 角色提示词生成工具\n")
    character = select_character()
    if character:
        build_prompt(character)
    else:
        print("👋 退出程序。")