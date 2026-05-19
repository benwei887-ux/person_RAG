from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
import re
from typing import Optional
from urllib.parse import urlparse

import requests

from base import Config, logger


@dataclass
class SearchResult:
    title: str
    url: str
    content: str
    published_date: Optional[str] = None


class WebSearchService:
    def __init__(self, config: Optional[Config] = None, llm: Optional[Callable[[str], object]] = None):
        self.config = config or Config()
        self.llm = llm
        self.session = requests.Session()

    def is_enabled(self) -> bool:
        return bool(self.config.WEB_SEARCH_ENABLED and self.config.TAVILY_API_KEY)

    def search(
        self,
        query: str,
        topic: str = "general",
        time_range: Optional[str] = None,
        include_domains: Optional[list[str]] = None,
    ) -> dict:
        if not self.is_enabled():
            raise RuntimeError("web_search_not_configured")

        body = {
            "query": query,
            "topic": topic,
            "search_depth": "basic",
            "include_answer": "basic",
            "include_raw_content": False,
            "max_results": self.config.WEB_SEARCH_MAX_RESULTS,
        }
        if time_range:
            body["time_range"] = time_range
        if include_domains:
            body["include_domains"] = include_domains
        if topic == "general" and self.config.WEB_SEARCH_COUNTRY:
            body["country"] = self.config.WEB_SEARCH_COUNTRY

        response = self.session.post(
            self.config.TAVILY_SEARCH_URL,
            headers={
                "Authorization": f"Bearer {self.config.TAVILY_API_KEY}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=self.config.WEB_SEARCH_TIMEOUT_SEC,
        )
        response.raise_for_status()
        return response.json()

    def answer_weather(self, search_query: str, language: str = "zh") -> str:
        search_query = self._localized_query(search_query, language, realtime_type="weather")
        payload = self.search(search_query, topic="general", include_domains=self.config.WEATHER_SEARCH_DOMAINS)
        results = self._parse_results(payload)
        if not results:
            return self._message("web_search_no_results", language)
        summarized = self._summarize_with_llm(
            user_query=search_query,
            answer=payload.get("answer"),
            results=results,
            language=language,
            realtime_type="weather",
        )
        if summarized:
            return summarized
        return self._format_weather_answer(search_query, payload.get("answer"), results, language)

    def answer_news(self, search_query: str, language: str = "zh") -> str:
        search_query = self._localized_query(search_query, language, realtime_type="news")
        payload = self.search(search_query, topic="news", time_range="day")
        results = self._parse_results(payload)
        if not results:
            return self._message("web_search_no_results", language)
        summarized = self._summarize_with_llm(
            user_query=search_query,
            answer=payload.get("answer"),
            results=results,
            language=language,
            realtime_type="news",
        )
        if summarized:
            return summarized
        return self._format_news_answer(search_query, payload.get("answer"), results, language)

    @staticmethod
    def _parse_results(payload: dict) -> list[SearchResult]:
        items = []
        for item in payload.get("results") or []:
            title = (item.get("title") or "").strip()
            url = (item.get("url") or "").strip()
            content = (item.get("content") or "").strip()
            if not title and not content:
                continue
            items.append(
                SearchResult(
                    title=title or content[:40],
                    url=url,
                    content=content,
                    published_date=item.get("published_date") or item.get("publishedDate"),
                )
            )
        return items

    def _format_weather_answer(
        self,
        search_query: str,
        answer: Optional[str],
        results: list[SearchResult],
        language: str,
    ) -> str:
        if language == "en":
            lines = ["Online weather lookup result:"]
            if answer:
                lines.append(answer.strip())
            lines.append("This is based on live web search, not the knowledge base.")
            return "\n".join(line for line in lines if line is not None)

        lines = ["联网天气查询结果："]
        if answer:
            lines.append(self._localized_summary(answer, results, language))
        else:
            lines.append(f"已检索：{search_query}")
        lines.append("以上为联网检索结果，不属于知识库依据。")
        return "\n".join(line for line in lines if line is not None)

    def _format_news_answer(
        self,
        search_query: str,
        answer: Optional[str],
        results: list[SearchResult],
        language: str,
    ) -> str:
        if language == "en":
            lines = ["Today's major news from live web search:"]
            if answer:
                lines.append(answer.strip())
            lines.append("This is based on live web search, not the knowledge base.")
            return "\n".join(line for line in lines if line is not None)

        lines = ["今日重大新闻联网检索结果："]
        if answer:
            lines.append(self._localized_summary(answer, results, language))
        lines.append("以上为联网检索结果，不属于知识库依据。")
        return "\n".join(line for line in lines if line is not None)

    @staticmethod
    def _format_source_lines(results: list[SearchResult], language: str, limit: int) -> list[str]:
        lines = []
        for index, result in enumerate(results[:limit], start=1):
            source = _source_name(result.url)
            date_part = f"（{result.published_date}）" if result.published_date and language != "en" else ""
            if language == "en":
                date_part = f" ({result.published_date})" if result.published_date else ""
                summary = _compact(result.content, 180)
                lines.append(f"{index}. {result.title}{date_part} - {source}\n   {summary}")
            else:
                summary = _compact(result.content, 120)
                title = _plain_text(result.title)
                lines.append(f"{index}. {title}{date_part} - {source}\n摘要：{summary}")
        return lines

    @staticmethod
    def _message(key: str, language: str) -> str:
        messages = {
            "web_search_no_results": {
                "zh": "联网搜索没有返回可用结果，请换个更明确的问法再试。",
                "en": "Live web search returned no usable results. Please try a more specific query.",
            },
        }
        language_messages = messages.get(key, {})
        return language_messages.get(language) or language_messages.get("zh") or ""

    def _summarize_with_llm(
        self,
        user_query: str,
        answer: Optional[str],
        results: list[SearchResult],
        language: str,
        realtime_type: str,
    ) -> Optional[str]:
        if not self.llm:
            return None

        prompt = self._build_summary_prompt(user_query, answer, results, language, realtime_type)
        try:
            summary = _collect_llm_text(self.llm(prompt)).strip()
        except Exception as exc:
            logger.error("web_search_llm_summary_failed query=%r error=%s", user_query, exc, exc_info=True)
            return None

        if not summary:
            return None

        disclaimer = (
            "以上为联网检索和 AI 汇总结果，不属于知识库依据。"
            if language != "en"
            else "This is an AI summary based on live web search, not the knowledge base."
        )
        summary = _remove_source_details(summary).strip()
        if not summary:
            return None

        lines = [summary, ""]
        lines.append(disclaimer)
        return "\n".join(line for line in lines if line is not None)

    @staticmethod
    def _build_summary_prompt(
        user_query: str,
        answer: Optional[str],
        results: list[SearchResult],
        language: str,
        realtime_type: str,
    ) -> str:
        output_language = "中文" if language == "zh" else "English"
        topic = "天气" if realtime_type == "weather" else "新闻"
        snippets = []
        for index, result in enumerate(results[:5], start=1):
            snippets.append(
                "\n".join(
                    [
                        f"[{index}] 标题: {result.title}",
                        f"时间: {result.published_date or '未知'}",
                        f"摘要: {_compact(result.content, 500)}",
                    ]
                )
            )

        return f"""
你正在根据联网搜索结果回答用户的{topic}问题。

用户问题/检索词：
{user_query}

搜索接口摘要：
{answer or "无"}

搜索结果：
{chr(10).join(snippets)}

要求：
1. 必须使用{output_language}回答。
2. 只依据上面的搜索结果汇总，不要编造未出现的信息。
3. 新闻问题请按要点列出 3-5 条；天气问题请给出简洁播报。
4. 不要输出 Markdown 标题，不要使用 #。
5. 不要输出来源链接、URL、引用编号或来源列表。
6. 如果搜索结果大多不是{output_language}，也要用{output_language}概括。
""".strip()

    @staticmethod
    def _format_link_lines(results: list[SearchResult], language: str, limit: int) -> list[str]:
        lines = []
        for index, result in enumerate(results[:limit], start=1):
            source = _source_name(result.url)
            title = _plain_text(result.title)
            if language == "en":
                lines.append(f"[{index}] {title} - {source}")
            else:
                lines.append(f"[{index}] {title} - {source}")
        return lines

    @staticmethod
    def _localized_query(query: str, language: str, realtime_type: str) -> str:
        if language != "zh":
            return query
        if realtime_type == "news":
            return f"{query} 中文 今日 重大新闻 中国"
        return f"{query} 中文"

    @staticmethod
    def _localized_summary(answer: Optional[str], results: list[SearchResult], language: str) -> str:
        if language != "zh":
            return (answer or "").strip()

        chinese_results = [
            result
            for result in results
            if _contains_chinese(result.title) or _contains_chinese(result.content)
        ]
        if chinese_results:
            summaries = []
            for result in chinese_results[:3]:
                text = _compact(result.content or result.title, 90)
                if text:
                    summaries.append(text)
            if summaries:
                return "；".join(summaries)

        return "已完成中文联网检索。下方列出主要来源和摘要；如来源内容为英文，请以链接原文为准。"


def _source_name(url: str) -> str:
    if not url:
        return "unknown"
    host = urlparse(url).netloc
    return host[4:] if host.startswith("www.") else host


def _plain_text(value: str) -> str:
    text = " ".join((value or "").split())
    return text.replace("#", "").strip()


def _contains_chinese(value: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in value or "")


def _collect_llm_text(output: object) -> str:
    if isinstance(output, str):
        return output
    chunks = []
    for token in output:
        if token:
            chunks.append(str(token))
    return "".join(chunks)


SOURCE_BLOCK_PATTERN = re.compile(
    r"(?:来源链接|参考来源|主要结果|source links?|sources?|links?)\s*[:：].*",
    re.IGNORECASE | re.DOTALL,
)
URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
REFERENCE_PATTERN = re.compile(r"(?:来源)?\[\d+(?:\]\[\d+)*\]|\[\d+(?:\]\[\d+)*\]")


def _remove_source_details(value: str) -> str:
    text = SOURCE_BLOCK_PATTERN.sub("", value or "")
    cleaned_lines = []
    for line in text.splitlines():
        if URL_PATTERN.search(line):
            continue
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        lowered = stripped.lower()
        if lowered.startswith(("来源链接", "参考来源", "source links", "sources:", "links:")):
            continue
        stripped = URL_PATTERN.sub("", stripped)
        stripped = REFERENCE_PATTERN.sub("", stripped)
        stripped = re.sub(r"\s{2,}", " ", stripped).strip()
        if stripped:
            cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines).strip()


def _compact(value: str, limit: int) -> str:
    text = " ".join((value or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."
