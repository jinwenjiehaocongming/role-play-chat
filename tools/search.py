# tools/search.py
from langchain_core.tools import tool
import time
import os
import requests
import dotenv
dotenv.load_dotenv()
@tool




def get_search(query: str, max_results: int = 5) -> str:
    """
    知识百科与资讯检索专用】获取旅游景点、美食推荐、历史事件、人物传记、公司财报、产品测评、比赛比分、新闻报道、学术概念、法律条文、汇率换算、股票行情、二手车价格、附近商户、营业时间、电话号码、地址导航。
    仅当问题包含以下高频检索词时启用：景点、美食、餐厅、酒店、攻略、门票、票价、历史、人物、传闻、事件、起诉、新品、发布、签约、融资、销量、测评、纠纷、热搜、汇率、算算、多少钱、哪里、何时、如何做、是什么、为什么。
    """
    # 1. 从环境变量中获取你的API Key
    api_key = os.getenv("BAIDU_API_KEY")
    if not api_key:
        return "错误：未找到百度 API Key，请在 .env 文件中设置 BAIDU_API_KEY。"

    # 2. 配置API的URL和请求头
    #    API地址来自官方文档
    url = "https://qianfan.baidubce.com/v2/ai_search/chat/completions"
    headers = {
        # 注意：官方使用的是 Bearer Token 格式
        "X-Appbuilder-Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # 3. 构造请求数据
    #    messages 是标准结构，search_source 指定使用百度搜索
    data = {
        "messages": [{"role": "user", "content": query}],
        "search_source": "baidu_search_v2",  # 使用V2版本的搜索
        "max_results": max_results  # 控制返回的结果数量
    }

    try:
        # 4. 发送POST请求给百度API
        response = requests.post(url, headers=headers, json=data, timeout=10)
        response.raise_for_status()  # 如果请求失败，会抛出异常

        # 5. 解析并格式化返回的JSON数据
        search_results = response.json()

        # 根据官方文档的结构，搜索结果在 'references' 字段中
        references = search_results.get("references", [])
        if not references:
            return "未找到相关搜索结果。"

        # 将结果整理成一个易读的字符串，可以包含标题、URL和摘要
        formatted_results = []
        for idx, item in enumerate(references[:max_results], 1):
            title = item.get("title", "无标题")
            url = item.get("url", "")
            content = item.get("content", "无摘要")[:200]  # 截取摘要前200个字符
            formatted_results.append(f"{idx}. {title}\n   URL: {url}\n   摘要: {content}\n")

        return "\n".join(formatted_results)

    except requests.exceptions.RequestException as e:
        return f"百度搜索API请求失败: {e}"
    except Exception as e:
        return f"处理搜索结果时出错: {e}"