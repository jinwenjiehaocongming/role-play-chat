# tools/__init__.py
from .weather import get_weather
from .search import get_search


# 所有工具的列表，用于构建索引和绑定给 Agent
ALL_TOOLS = [get_weather, get_search]

# 工具名到工具对象的映射，便于动态调用
TOOLS_MAP = {tool.name: tool for tool in ALL_TOOLS}