# tools/weather.py
from langchain_core.tools import tool
import time

@tool
def get_weather(city: str) -> str:
    """【气象数据专用】获取当前气温、降雨概率、湿度、风速、气压、体感温度、能见度、日出日落时间。
    仅当问题包含以下高频气象词时启用：温度、降雨、下雨、降水、刮风、风速、台风、暴雪、结冰、寒潮、热浪、湿度、闷热、紫外线、AQI、空气质量、沙尘、气象台。
    """
    import requests
    try:
        url = f"https://wttr.in/{city}?format=%C+%t"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return response.text.strip()
    except Exception as e:
        return f"天气查询失败：{e}"