# -*- coding: utf-8 -*-
import re
from typing import Optional

from base.subject_profiles import get_subject_profile


ROLE_IDENTITY = "role_identity"
ROLE_CAPABILITY = "role_capability"
ROLE_FACT = "role_fact"
GENERAL = "general"

_WAKE_WORD_PREFIX_PATTERN = re.compile(
    r"^\s*hey\s*,?\s*andy(?:\s*[,，。.!?！？;；:：]\s*|\s+)?(?P<query>.*)$",
    re.IGNORECASE,
)
_TRAILING_PUNCTUATION = "?？!！.。,，;；:："

_IDENTITY_CN_PHRASES = (
    "你是谁",
    "您是谁",
    "你叫什么",
    "你叫什么名字",
    "你的名字",
    "你是什么助手",
    "你代表谁",
    "介绍一下你自己",
    "介绍你自己",
    "自我介绍",
)
_IDENTITY_EN_PHRASES = (
    "who are you",
    "what are you",
)

_CAPABILITY_CN_PHRASES = (
    "你能做什么",
    "你可以做什么",
    "你会做什么",
    "你能回答什么",
    "你能帮我什么",
    "你能帮我做什么",
    "你有什么能力",
    "你有哪些能力",
)
_CAPABILITY_EN_PHRASES = (
    "what can you do",
)

_STRONG_FACT_KEYWORDS = (
    "法人",
    "法定代表人",
    "法人代表",
    "地址",
    "电话",
    "联系方式",
    "邮箱",
    "价格",
    "报价",
    "费用",
    "收费",
    "参数",
    "规格",
    "型号",
    "配置",
    "售后",
    "保修",
    "资质",
    "证书",
    "客户案例",
    "案例",
    "合同",
    "发票",
    "付款",
)
_BROAD_FACT_KEYWORDS = (
    "产品",
    "服务",
    "课程",
    "公司",
    "机构",
    "业务",
    "解决方案",
)
_CREATIVE_TASK_KEYWORDS = (
    "帮我写",
    "写一段",
    "写一个",
    "生成",
    "创作",
    "润色",
    "改写",
    "起草",
    "文案",
    "宣传文案",
    "翻译",
)


def normalize_question(text: str) -> str:
    if not text:
        return ""

    value = str(text).strip()
    if not value:
        return ""

    wake_match = _WAKE_WORD_PREFIX_PATTERN.match(value)
    if wake_match:
        value = wake_match.group("query").strip()

    value = re.sub(r"\s+", " ", value).strip()
    value = value.rstrip(_TRAILING_PUNCTUATION).strip()
    return value.lower()


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def _matches_english_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    return any(text == phrase or text.startswith(f"{phrase} ") for phrase in phrases)


def classify_role_question_intent(question: str, source_filter: Optional[str] = None) -> str:
    if not source_filter:
        return GENERAL

    normalized = normalize_question(question)
    if not normalized:
        return GENERAL

    if _contains_any(normalized, _IDENTITY_CN_PHRASES) or _matches_english_phrase(
        normalized, _IDENTITY_EN_PHRASES
    ):
        return ROLE_IDENTITY

    if _contains_any(normalized, _CAPABILITY_CN_PHRASES) or _matches_english_phrase(
        normalized, _CAPABILITY_EN_PHRASES
    ):
        return ROLE_CAPABILITY

    if _contains_any(normalized, _STRONG_FACT_KEYWORDS):
        return ROLE_FACT

    if _contains_any(normalized, _CREATIVE_TASK_KEYWORDS):
        return GENERAL

    if _contains_any(normalized, _BROAD_FACT_KEYWORDS):
        return ROLE_FACT

    return GENERAL


def is_role_fact_question(question: str, source_filter: Optional[str] = None) -> bool:
    return classify_role_question_intent(question, source_filter) == ROLE_FACT


def build_role_enhanced_query(question: str, source_filter: Optional[str] = None) -> str:
    original_question = (question or "").strip()
    if not source_filter:
        return original_question

    normalized = normalize_question(original_question)
    profile = get_subject_profile(source_filter)
    display_name = (profile.get("display_name") or str(source_filter)).strip()

    expanded_terms = []
    expansion_rules = (
        (("法人", "法定代表人", "法人代表"), ("法定代表人", "法人代表")),
        (("电话", "联系方式"), ("联系电话", "客服", "联系方式")),
        (("地址",), ("公司地址", "办公地址")),
        (("价格", "报价", "费用", "收费"), ("价格", "报价", "费用", "收费")),
        (("参数", "规格", "型号", "配置"), ("产品参数", "规格", "型号", "配置")),
        (("售后", "保修"), ("售后政策", "保修")),
        (("资质", "证书"), ("资质", "证书")),
        (("案例", "客户案例"), ("客户案例", "项目案例")),
    )
    for triggers, terms in expansion_rules:
        if any(trigger in normalized for trigger in triggers):
            expanded_terms.extend(terms)

    parts = []
    seen = set()
    for value in (display_name, original_question, *expanded_terms):
        item = (value or "").strip()
        if not item or item in seen:
            continue
        seen.add(item)
        parts.append(item)

    return " ".join(parts).strip()
