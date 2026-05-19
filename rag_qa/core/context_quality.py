# -*- coding: utf-8 -*-
import json
import re
import time
from typing import Optional


CONTEXT_ENOUGH_PROMPT = """
请判断以下知识库检索结果是否足以回答用户问题。

判断标准：
1. 如果检索结果直接包含答案，或包含可推导答案的事实，返回 true。
2. 如果检索结果只是关键词相似，但没有回答问题所需事实，返回 false。
3. 如果用户问题是闲聊、写作、翻译、代码、计算等知识库外任务，返回 false。
4. 不要使用你自己的知识，只判断检索结果本身。
5. 严格输出 JSON，不要输出 Markdown，不要输出解释文字。

JSON 格式：
{{
  "enough": true,
  "reason": "检索结果包含公司背景、业务范围和产品信息"
}}

用户问题：
{query}

检索结果：
{docs}
"""


class ContextQualityJudge:
    def __init__(self, llm=None, config=None, logger=None):
        self.llm = llm
        self.config = config
        self.logger = logger

    def _cfg(self, name, default):
        return getattr(self.config, name, default)

    def judge(self, query, docs, source_filter=None):
        docs = docs or []
        if not docs:
            self._log(
                "context_quality_basic_failed",
                query=query,
                source_filter=source_filter,
                docs_count=0,
                total_chars=0,
                reason="no_docs",
            )
            return False, "no_docs"

        basic_enough, basic_reason, total_chars = self.has_basic_context(docs)
        if not basic_enough:
            self._log(
                "context_quality_basic_failed",
                query=query,
                source_filter=source_filter,
                docs_count=len(docs),
                total_chars=total_chars,
                reason=basic_reason,
            )
            return False, basic_reason

        score_result, score_reason, score_info = self.judge_by_score(docs)
        if score_result is True:
            self._log(
                "context_quality_score_enough",
                query=query,
                source_filter=source_filter,
                docs_count=len(docs),
                total_chars=total_chars,
                reason=score_reason,
                **score_info,
            )
            return True, score_reason
        if score_result is False:
            self._log(
                "context_quality_score_low",
                query=query,
                source_filter=source_filter,
                docs_count=len(docs),
                total_chars=total_chars,
                reason=score_reason,
                **score_info,
            )
            return False, score_reason

        self._log(
            "context_quality_score_uncertain",
            query=query,
            source_filter=source_filter,
            docs_count=len(docs),
            total_chars=total_chars,
            reason=score_reason,
            **score_info,
        )

        if self._cfg("CONTEXT_QUALITY_LLM_JUDGE_ENABLED", True):
            llm_result, llm_reason = self.judge_by_llm(query, docs, source_filter=source_filter)
            return llm_result, llm_reason

        return True, "score_uncertain_use_docs"

    def has_basic_context(self, docs):
        min_doc_count = self._cfg("CONTEXT_QUALITY_MIN_DOC_COUNT", 1)
        min_single_chars = self._cfg("CONTEXT_QUALITY_MIN_SINGLE_DOC_CHARS", 80)
        min_total_chars = self._cfg("CONTEXT_QUALITY_MIN_TOTAL_CHARS", 200)

        useful_docs = [
            doc for doc in docs
            if len((getattr(doc, "page_content", "") or "").strip()) >= min_single_chars
        ]
        total_chars = sum(len((getattr(doc, "page_content", "") or "").strip()) for doc in useful_docs)

        if len(useful_docs) < min_doc_count:
            return False, "context_too_short", total_chars
        if total_chars < min_total_chars:
            return False, "context_total_too_short", total_chars
        return True, "basic_enough", total_chars

    def judge_by_score(self, docs):
        scores = []
        for doc in docs:
            metadata = getattr(doc, "metadata", {}) or {}
            score = metadata.get("rerank_score")
            if score is None:
                continue
            try:
                scores.append(float(score))
            except (TypeError, ValueError):
                continue

        if not scores:
            return None, "score_missing", {"top1_score": None, "top3_avg_score": None}

        top1 = scores[0]
        top3 = scores[:3]
        top3_avg = sum(top3) / len(top3)

        if (
            top1 >= self._cfg("CONTEXT_QUALITY_RERANK_TOP1_ENOUGH_SCORE", 0.45)
            or top3_avg >= self._cfg("CONTEXT_QUALITY_RERANK_TOP3_AVG_ENOUGH_SCORE", 0.35)
        ):
            return True, "score_enough", {"top1_score": top1, "top3_avg_score": top3_avg}

        if (
            top1 < self._cfg("CONTEXT_QUALITY_RERANK_TOP1_LOW_SCORE", 0.20)
            and top3_avg < self._cfg("CONTEXT_QUALITY_RERANK_TOP3_AVG_LOW_SCORE", 0.15)
        ):
            return False, "score_too_low", {"top1_score": top1, "top3_avg_score": top3_avg}

        return None, "score_uncertain", {"top1_score": top1, "top3_avg_score": top3_avg}

    def judge_by_llm(self, query, docs, source_filter=None):
        if not self.llm:
            reason = "llm_missing_use_docs" if source_filter else "llm_missing_no_source"
            return bool(source_filter), reason

        started_at = time.time()
        try:
            prompt = CONTEXT_ENOUGH_PROMPT.format(
                query=query,
                docs=self.format_docs_for_judge(docs),
            )
            raw = self._collect_llm_text(prompt)
            data = self._parse_json(raw)
            enough = bool(data.get("enough"))
            reason = "llm_enough" if enough else "llm_not_enough"
            self._log(
                "context_quality_llm_enough" if enough else "context_quality_llm_not_enough",
                query=query,
                source_filter=source_filter,
                docs_count=len(docs),
                reason=data.get("reason") or reason,
                latency=round(time.time() - started_at, 3),
            )
            return enough, reason
        except Exception as e:
            fallback = (
                self._cfg("CONTEXT_QUALITY_DEFAULT_ON_LLM_ERROR_WITH_SOURCE", True)
                if source_filter
                else self._cfg("CONTEXT_QUALITY_DEFAULT_ON_LLM_ERROR_WITHOUT_SOURCE", False)
            )
            reason = "llm_judge_failed_use_docs" if fallback else "llm_judge_failed_no_source"
            self._log(
                "context_quality_llm_judge_failed",
                query=query,
                source_filter=source_filter,
                docs_count=len(docs),
                reason=reason,
                error=str(e),
                latency=round(time.time() - started_at, 3),
            )
            return fallback, reason

    def format_docs_for_judge(self, docs):
        limit = self._cfg("CONTEXT_QUALITY_JUDGE_DOC_LIMIT", 5)
        doc_chars = self._cfg("CONTEXT_QUALITY_JUDGE_DOC_CHARS", 1200)
        blocks = []
        for idx, doc in enumerate((docs or [])[:limit], 1):
            content = (getattr(doc, "page_content", "") or "").strip()[:doc_chars]
            metadata = getattr(doc, "metadata", {}) or {}
            source = metadata.get("source") or "unknown"
            score = metadata.get("rerank_score")
            score_text = f"\n重排分数：{score}" if score is not None else ""
            blocks.append(f"[文档{idx}]\n来源：{source}{score_text}\n内容：{content}")
        return "\n\n".join(blocks)

    def _collect_llm_text(self, prompt):
        output = self.llm(prompt)
        if isinstance(output, str):
            return output.strip()
        chunks = []
        for token in output:
            if token:
                chunks.append(str(token))
        return "".join(chunks).strip()

    @staticmethod
    def _parse_json(raw):
        text = (raw or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json|JSON)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            text = match.group(0)
        return json.loads(text)

    def _log(self, event, **kwargs):
        if self.logger:
            self.logger.info("%s %s", event, kwargs)
