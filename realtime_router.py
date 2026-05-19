import re
from typing import Optional


WEATHER_KEYWORDS = (
    "天气",
    "气温",
    "温度",
    "下雨",
    "降雨",
    "湿度",
    "空气质量",
    "风力",
    "weather",
)

NEWS_KEYWORDS = (
    "新闻",
    "要闻",
    "热点",
    "头条",
    "最新消息",
    "重大新闻",
    "news",
)

FILLER_PATTERNS = (
    "请问",
    "帮我",
    "帮忙",
    "查一下",
    "查查",
    "告诉我",
    "播报",
    "我想知道",
    "想知道",
    "帮我看下",
    "帮我查下",
    "给我",
)

TIME_PATTERNS = (
    "今天",
    "今日",
    "现在",
    "当前",
    "此刻",
    "这会儿",
    "今晚",
    "明天",
    "明日",
    "最近",
    "目前",
)

QUESTION_PATTERNS = (
    "怎么样",
    "怎样",
    "如何",
    "多少度",
    "几度",
    "冷吗",
    "热吗",
    "会不会",
    "会下雨吗",
    "下雨吗",
    "吗",
    "呢",
    "呀",
    "啊",
)

EN_CITY_PATTERNS = (
    re.compile(r"\bweather\s+in\s+([a-zA-Z][a-zA-Z\s-]{1,40})", re.IGNORECASE),
    re.compile(r"\b([a-zA-Z][a-zA-Z\s-]{1,40})\s+weather\b", re.IGNORECASE),
)
CHINESE_CITY_PATTERN = re.compile(r"([\u4e00-\u9fff]{2,12}(?:市|区|县|州|镇|乡|旗|盟)?)")


def is_weather_query(question: str) -> bool:
    normalized = (question or "").strip().lower()
    return bool(normalized) and any(keyword in normalized for keyword in WEATHER_KEYWORDS)


def is_news_query(question: str) -> bool:
    normalized = (question or "").strip().lower()
    return bool(normalized) and any(keyword in normalized for keyword in NEWS_KEYWORDS)


def extract_city_candidate(question: str) -> Optional[str]:
    raw = (question or "").strip()
    if not raw:
        return None

    for pattern in EN_CITY_PATTERNS:
        match = pattern.search(raw)
        if match:
            return _clean_candidate(match.group(1), is_english=True)

    normalized = raw.lower()
    for item in WEATHER_KEYWORDS:
        normalized = normalized.replace(item, " ")
    for item in FILLER_PATTERNS + TIME_PATTERNS + QUESTION_PATTERNS:
        normalized = normalized.replace(item, " ")
    normalized = re.sub(r"[，。！？、,.!?:：;/\\_()\[\]{}-]+", " ", normalized)
    normalized = normalized.replace("的", " ").replace("在", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return None

    match = CHINESE_CITY_PATTERN.search(normalized)
    if match:
        return _clean_candidate(match.group(1))

    condensed = re.sub(r"\s+", "", normalized)
    if 2 <= len(condensed) <= 12 and re.fullmatch(r"[\u4e00-\u9fff]+", condensed):
        return condensed
    return None


def build_weather_search_query(question: str, location: Optional[object] = None) -> Optional[str]:
    if not is_weather_query(question):
        return None

    city = extract_city_candidate(question)
    if city:
        return f"{city} 今天 天气 实时 温度"

    # A coordinate query is less stable than a city query, but keeps Android
    # location payloads useful when the user asks only "how is the weather".
    if location and getattr(location, "latitude", None) is not None and getattr(location, "longitude", None) is not None:
        return f"{location.latitude:.4f},{location.longitude:.4f} 附近 今天 天气 实时 温度"
    return None


def build_news_search_query(question: str) -> str:
    normalized = (question or "").strip()
    return normalized or "今日重大新闻"


def _clean_candidate(value: str, is_english: bool = False) -> Optional[str]:
    candidate = (value or "").strip(" ,.?？!！")
    if not candidate:
        return None
    if is_english:
        candidate = re.sub(r"\s+", " ", candidate).strip()
        return candidate if len(candidate) >= 2 else None
    candidate = candidate.replace("天气", "").strip()
    candidate = re.sub(r"[^\u4e00-\u9fff]", "", candidate)
    return candidate if 2 <= len(candidate) <= 12 else None
