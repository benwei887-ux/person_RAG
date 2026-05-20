import asyncio
import json
import mimetypes
import os
import re
import shutil
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.websockets import WebSocketDisconnect

from base import RoleStore, logger
from base.role_store import build_default_role_system_prompt
from base.subject_profiles import get_subject_profile, list_subject_profiles
from base.tts_service import AliyunTTSService
from new_main import IntegratedQASystem
from rag_qa.core.document_processor import process_uploaded_files
from rag_qa.core.question_intent import normalize_question
from realtime_router import (
    build_news_search_query,
    build_weather_search_query,
    is_news_query,
    is_weather_query,
)
from web_search_service import WebSearchService


logger.info("开始初始化 QA 系统...")
qa_system = IntegratedQASystem()
tts_service = AliyunTTSService()
role_store = RoleStore()
web_search_service = WebSearchService(llm=qa_system.call_dashscope)
logger.info("QA 系统初始化完成")

app = FastAPI(title="问答系统 API", description="集成 MySQL 和 RAG 的智能问答系统")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

GREETING_PATTERNS = [
    {"pattern": r"^(你好|您好|hi|hello|hey,?\s*andy[,.!?。！？]?|xin chào|xin chao)$", "intent": "hello"},
    {"pattern": r"^(你是谁|您是谁|你叫什么|你的名字|你是什么助手|你代表谁|介绍一下你自己|who are you|what are you|bạn là ai|ban la ai)$", "intent": "identity"},
    {"pattern": r"^(在吗|在不在|有人吗|are you there|bạn có đó không|ban co do khong)$", "intent": "online"},
    {"pattern": r"^(干啥呢|你在干啥|做什么呢|你能做什么|你可以做什么|你能回答什么|你能帮我什么|你有什么能力|what can you do|bạn làm được gì|ban lam duoc gi)$", "intent": "capability"},
]
ENGLISH_WAKE_WORD = "Hey,Andy"
ENGLISH_WAKE_WORD_PREFIX_PATTERN = re.compile(
    r"^\s*hey\s*,?\s*andy(?:\s*[,，。.!?？]\s*|\s+)(?P<query>.+)$",
    re.IGNORECASE,
)

SUPPORTED_UPLOAD_EXTENSIONS = {
    ".txt",
    ".md",
    ".pdf",
    ".docx",
    ".pptx",
    ".png",
    ".jpg",
    ".jpeg",
}

FAQ_QUESTIONS = [
    "介绍一下你们的公司",
    "你们公司卖什么产品？",
    "你是谁？",
]


class LocationPayload(BaseModel):
    latitude: float
    longitude: float
    accuracy: Optional[float] = None


class QueryRequest(BaseModel):
    query: str
    source_filter: Optional[str] = None
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    location: Optional[LocationPayload] = None


class QueryResponse(BaseModel):
    answer: str
    is_streaming: bool
    role_profile: dict
    session_id: str
    processing_time: float


class TTSRequest(BaseModel):
    text: str
    voice_id: Optional[str] = None
    source_filter: Optional[str] = None


class RoleCreateRequest(BaseModel):
    name: str
    voice_id: Optional[str] = None
    system_prompt: Optional[str] = None


class RoleUpdateRequest(BaseModel):
    display_name: Optional[str] = None
    voice_id: Optional[str] = None
    system_prompt: Optional[str] = None


DEFAULT_SERVICE_PORT = int(os.getenv("QA_SERVICE_PORT", os.getenv("PORT", "8000")))
DEFAULT_EMOTION = {
    "type": "neutral",
    "confidence": 1.0,
    "positive": 0.0,
    "negative": 0.0,
    "neutral": 1.0,
}
IMAGE_MARKDOWN_PATTERN = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
HTML_IMAGE_PATTERN = re.compile(r"<img[^>]+src=['\"]([^'\"]+)['\"]", re.IGNORECASE)
COMMAND_PREFIX_PATTERN = re.compile(r"^(?:请你|麻烦你|你帮我|请|麻烦|帮我|给我)+")
COMMAND_DEVICE_HINTS = (
    "灯",
    "空调",
    "风扇",
    "电视",
    "投影",
    "投影仪",
    "屏幕",
    "摄像头",
    "门",
    "窗",
    "设备",
    "电源",
)
BACKGROUND_INDEX_MAP = {
    "0": 0,
    "零": 0,
    "1": 1,
    "一": 1,
    "2": 2,
    "二": 2,
    "3": 3,
    "三": 3,
}


def resolve_source_filter(source_filter: Optional[str]) -> Optional[str]:
    normalized = (source_filter or "").strip()
    if normalized:
        return normalized

    roles = role_store.list_roles()
    if len(roles) == 1:
        default_role = roles[0]["key"]
        logger.info("compat request auto-selected sole role: %s", default_role)
        return default_role

    return None


def strip_english_wake_word_prefix(text: Optional[str]) -> str:
    value = (text or "").strip()
    match = ENGLISH_WAKE_WORD_PREFIX_PATTERN.match(value)
    if match:
        return match.group("query").strip()
    return value


VIETNAMESE_CHARS_PATTERN = re.compile(
    r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]",
    re.IGNORECASE,
)


def detect_response_language(text: Optional[str], accept_language: Optional[str] = None) -> str:
    value = (text or "").strip()
    lower_value = value.lower()
    if re.search(r"[\u4e00-\u9fff]", value):
        return "zh"
    vietnamese_markers = (
        "xin chao",
        "ban ",
        " toi ",
        " la ",
        " khong",
        " duoc",
        " lam",
        " gi",
    )
    if VIETNAMESE_CHARS_PATTERN.search(value) or any(marker in f" {lower_value} " for marker in vietnamese_markers):
        return "vi"
    if re.search(r"[A-Za-z]", value):
        return "en"

    header = (accept_language or "").lower()
    if header.startswith("vi"):
        return "vi"
    if header.startswith("en"):
        return "en"
    return "zh"


REALTIME_LOCALIZED_MESSAGES = {
    "web_search_city_missing": {
        "zh": "这是天气查询，但当前没有可用城市。请直接告诉我城市名称，例如“广州今天天气怎么样”。",
        "en": "This is a weather query, but no city is available. Please tell me the city name directly, for example: weather in Guangzhou.",
        "vi": "This weather query needs a city name.",
    },
    "web_search_unavailable": {
        "zh": "联网搜索服务暂时不可用，请稍后再试。",
        "en": "Live web search is temporarily unavailable. Please try again later.",
        "vi": "Live web search is temporarily unavailable.",
    },
    "web_search_not_configured": {
        "zh": "后端还没有配置联网搜索 API Key，当前无法查询实时天气或新闻。",
        "en": "The backend web search API key is not configured yet, so real-time weather or news lookup is unavailable.",
        "vi": "The backend web search API key is not configured yet.",
    },
}


def localized_text(key: str, language: str = "zh", **kwargs) -> str:
    messages = {
        "use_websocket": {
            "zh": "请使用 WebSocket 接口获取流式响应",
            "en": "Please use the WebSocket API to receive the streaming response.",
            "vi": "Vui lòng sử dụng API WebSocket để nhận phản hồi dạng luồng.",
        },
        "empty_question": {
            "zh": "问题不能为空",
            "en": "The question cannot be empty.",
            "vi": "Câu hỏi không được để trống.",
        },
        "empty_text": {
            "zh": "text 不能为空",
            "en": "text cannot be empty.",
            "vi": "text không được để trống.",
        },
        "apk_latest": {
            "zh": "当前已是最新版本",
            "en": "You are already on the latest version.",
            "vi": "Hiện đã là phiên bản mới nhất.",
        },
        "shutdown_compat": {
            "zh": "兼容接口已响应，当前未执行真实关机命令",
            "en": "The compatibility API has responded. No real shutdown command was executed.",
            "vi": "API tương thích đã phản hồi. Hiện chưa thực thi lệnh tắt máy thật.",
        },
        "reboot_compat": {
            "zh": "兼容接口已响应，当前未执行真实重启命令",
            "en": "The compatibility API has responded. No real reboot command was executed.",
            "vi": "API tương thích đã phản hồi. Hiện chưa thực thi lệnh khởi động lại thật.",
        },
        "missing_role_context": {
            "zh": "当前仅检索 {subject_name} 知识库，但没有找到足够相关的内容。请换个问法，或清空角色 Key 后再试。",
            "en": "Only the {subject_name} knowledge base was searched, but not enough relevant content was found. Please rephrase your question, or clear the role key and try again.",
            "vi": "Hiện chỉ tìm kiếm trong kho tri thức {subject_name}, nhưng không tìm thấy đủ nội dung liên quan. Vui lòng diễn đạt lại câu hỏi, hoặc xóa role key rồi thử lại.",
        },
        "greeting_identity_role": {
            "zh": "我是{teacher_role}，你可以问我与{subject_name}知识库相关的问题。",
            "en": "I am the {teacher_role}. You can ask me questions related to the {subject_name} knowledge base.",
            "vi": "Tôi là {teacher_role}. Bạn có thể hỏi tôi các câu hỏi liên quan đến kho tri thức {subject_name}.",
        },
        "greeting_hello_role": {
            "zh": "你好，我是{teacher_role}，可以为你解答与{subject_name}知识库相关的问题。",
            "en": "Hello, I am the {teacher_role}. I can answer questions related to the {subject_name} knowledge base.",
            "vi": "Xin chào, tôi là {teacher_role}. Tôi có thể trả lời các câu hỏi liên quan đến kho tri thức {subject_name}.",
        },
        "greeting_online_role": {
            "zh": "我在，我是{teacher_role}，你可以继续提问与{subject_name}知识库相关的问题。",
            "en": "I am here. I am the {teacher_role}, and you can continue asking questions related to the {subject_name} knowledge base.",
            "vi": "Tôi đang ở đây. Tôi là {teacher_role}, bạn có thể tiếp tục đặt câu hỏi liên quan đến kho tri thức {subject_name}.",
        },
        "greeting_capability_role": {
            "zh": "我正在待命，目前以{teacher_role}身份为你服务，你可以继续提问与{subject_name}知识库相关的问题。",
            "en": "I am ready. I am currently serving as the {teacher_role}, and you can continue asking questions related to the {subject_name} knowledge base.",
            "vi": "Tôi đang sẵn sàng. Hiện tôi phục vụ với vai trò {teacher_role}, bạn có thể tiếp tục đặt câu hỏi liên quan đến kho tri thức {subject_name}.",
        },
        "greeting_identity_general": {
            "zh": "我是智能问答助手，你可以先选择一个角色知识库，再问我对应知识库的问题。",
            "en": "I am an intelligent Q&A assistant. You can select a role knowledge base first, then ask questions about that knowledge base.",
            "vi": "Tôi là trợ lý hỏi đáp thông minh. Bạn có thể chọn một kho tri thức theo vai trò trước, rồi đặt câu hỏi về kho tri thức đó.",
        },
        "greeting_hello_general": {
            "zh": "你好，我是智能问答助手，你可以先选择一个角色知识库，再开始提问。",
            "en": "Hello, I am an intelligent Q&A assistant. You can select a role knowledge base first, then start asking questions.",
            "vi": "Xin chào, tôi là trợ lý hỏi đáp thông minh. Bạn có thể chọn một kho tri thức theo vai trò trước, rồi bắt đầu đặt câu hỏi.",
        },
        "greeting_online_general": {
            "zh": "我在，你可以先选择一个角色知识库，再继续提问。",
            "en": "I am here. You can select a role knowledge base first, then continue asking questions.",
            "vi": "Tôi đang ở đây. Bạn có thể chọn một kho tri thức theo vai trò trước, rồi tiếp tục đặt câu hỏi.",
        },
        "greeting_capability_general": {
            "zh": "我可以基于不同角色绑定的知识库回答问题，你可以先选择角色，再继续提问。",
            "en": "I can answer questions based on knowledge bases bound to different roles. You can select a role first, then continue asking questions.",
            "vi": "Tôi có thể trả lời câu hỏi dựa trên các kho tri thức được gắn với từng vai trò. Bạn có thể chọn vai trò trước, rồi tiếp tục đặt câu hỏi.",
        },
        "greeting_default_general": {
            "zh": "你好，我是智能问答助手。",
            "en": "Hello, I am an intelligent Q&A assistant.",
            "vi": "Xin chào, tôi là trợ lý hỏi đáp thông minh.",
        },
    }
    messages.update(REALTIME_LOCALIZED_MESSAGES)
    language_messages = messages.get(key, {})
    template = language_messages.get(language) or language_messages.get("zh") or ""
    return template.format(**kwargs)


def build_missing_role_context_response(source_filter: Optional[str], question: Optional[str] = None) -> str:
    profile = get_subject_profile(source_filter)
    return localized_text(
        "missing_role_context",
        detect_response_language(question),
        subject_name=profile["display_name"],
    )


def _compat_location(data: Optional[dict]) -> Optional[LocationPayload]:
    if not isinstance(data, dict):
        return None

    location_data = data.get("location")
    if isinstance(location_data, str):
        try:
            location_data = json.loads(location_data)
        except json.JSONDecodeError:
            location_data = None

    if not isinstance(location_data, dict):
        latitude = data.get("latitude")
        longitude = data.get("longitude")
        accuracy = data.get("accuracy")
        if latitude is None or longitude is None:
            return None
        location_data = {
            "latitude": latitude,
            "longitude": longitude,
            "accuracy": accuracy,
        }

    try:
        return LocationPayload.model_validate(location_data)
    except Exception:
        logger.warning("invalid_location_payload payload=%r", location_data)
        return None


def _build_realtime_answer(question: str, location: Optional[LocationPayload]) -> Optional[str]:
    if not (is_weather_query(question) or is_news_query(question)):
        return None

    language = detect_response_language(question)
    if not web_search_service.config.WEB_SEARCH_ENABLED:
        return localized_text("web_search_unavailable", language)

    if not web_search_service.config.TAVILY_API_KEY:
        return localized_text("web_search_not_configured", language)

    try:
        if is_weather_query(question):
            search_query = build_weather_search_query(question, location=location)
            if not search_query:
                return localized_text("web_search_city_missing", language)
            return web_search_service.answer_weather(search_query, language=language)

        search_query = build_news_search_query(question)
        return web_search_service.answer_news(search_query, language=language)
    except RuntimeError as exc:
        if str(exc) == "web_search_not_configured":
            return localized_text("web_search_not_configured", language)
        logger.error("realtime_search_runtime_error query=%r error=%s", question, exc, exc_info=True)
    except Exception as exc:
        logger.error("realtime_search_failed query=%r error=%s", question, exc, exc_info=True)
    return localized_text("web_search_unavailable", language)


def build_done_event(
    source: str,
    text: str = "",
    agent: Optional[str] = None,
    event_type: str = "chat",
    extra: Optional[dict] = None,
) -> dict:
    payload = {
        "done": True,
        "source": source,
        "type": event_type,
        "emotion": dict(DEFAULT_EMOTION),
    }
    if agent:
        payload["agent"] = agent
        payload["web_search"] = False
    if extra:
        payload.update(extra)
    return payload


def _compact_text(text: str) -> str:
    return re.sub(r"[\s\u3000，。！？、,.!?；;：:]+", "", (text or "").strip())


def _strip_command_prefix(text: str) -> str:
    return COMMAND_PREFIX_PATTERN.sub("", text, count=1)


def _build_command(
    command: str,
    response: str,
    target: str = "",
    params: Optional[dict] = None,
) -> dict:
    return {
        "command": command,
        "target": target,
        "params": dict(params or {}),
        "response": response,
    }


def _parse_background_index(text: str) -> int:
    digit_match = re.search(r"背景([0-3])", text)
    if digit_match:
        return int(digit_match.group(1))

    for key, value in BACKGROUND_INDEX_MAP.items():
        if f"背景{key}" in text or f"第{key}" in text:
            return value

    return 1


def _extract_number(text: str, default: int) -> int:
    match = re.search(r"(\d{1,3})", text)
    if not match:
        return default
    return max(0, min(100, int(match.group(1))))


def parse_command(input_text: str) -> Optional[dict]:
    raw_text = (input_text or "").strip()
    if not raw_text:
        return None

    compact_text = _compact_text(raw_text)
    normalized_text = _strip_command_prefix(compact_text)
    if not normalized_text:
        return None

    if any(keyword in normalized_text for keyword in ("重启服务器", "重启电脑", "重启系统")):
        return _build_command("reboot_server", "好的，正在准备重启。", target="server")

    if any(keyword in normalized_text for keyword in ("关闭服务器", "关闭电脑", "关闭系统", "关机")):
        return _build_command("shutdown_server", "好的，正在准备关机。", target="server")

    if any(keyword in normalized_text for keyword in ("清除背景", "去掉背景", "删除背景", "无背景", "恢复背景")):
        return _build_command(
            "change_background",
            "好的，已经清除背景。",
            target="none",
            params={"bg_index": 0},
        )

    if "背景" in normalized_text and (
        any(keyword in normalized_text for keyword in ("切换背景", "换背景", "换个背景", "更换背景"))
        or re.fullmatch(r"背景[0-3一二三零]?", normalized_text)
    ):
        bg_index = _parse_background_index(normalized_text)
        target = "none" if bg_index == 0 else f"bg{bg_index}"
        response = "好的，已经清除背景。" if bg_index == 0 else f"好的，已经切换到背景{bg_index}。"
        return _build_command(
            "change_background",
            response,
            target=target,
            params={"bg_index": bg_index},
        )

    if any(keyword in normalized_text for keyword in ("跳舞", "跳个舞", "舞蹈")):
        return _build_command("dance", "好的，我来给你跳一支舞。")

    if ("音量" in normalized_text or "声音" in normalized_text) and any(
        keyword in normalized_text for keyword in ("调", "设", "大", "小", "高", "低", "增", "减", "到", "成")
    ):
        if any(keyword in normalized_text for keyword in ("调大", "增大", "加大", "提高", "高一点", "大一点", "大点")):
            return _build_command(
                "set_volume",
                "好的，正在调大音量。",
                params={"action": "up", "value": _extract_number(normalized_text, 10)},
            )
        if any(keyword in normalized_text for keyword in ("调小", "减小", "降低", "低一点", "小一点", "小点")):
            return _build_command(
                "set_volume",
                "好的，正在调小音量。",
                params={"action": "down", "value": _extract_number(normalized_text, 10)},
            )
        return _build_command(
            "set_volume",
            "好的，正在调整音量。",
            params={"action": "set", "value": _extract_number(normalized_text, 50)},
        )

    if normalized_text.startswith("播放"):
        target = normalized_text[2:] or "音乐"
        return _build_command("play", f"好的，正在播放{target}。", target=target)

    if normalized_text in {"暂停", "暂停播放"} or normalized_text.startswith("暂停播放"):
        return _build_command("pause", "好的，已经暂停播放。")

    if normalized_text in {"停止", "停止播放"} or normalized_text.startswith("停止播放"):
        return _build_command("stop", "好的，已经停止播放。")

    if any(keyword in normalized_text for keyword in ("开灯", "打开灯", "开启灯")):
        return _build_command("turn_on", "好的，正在打开灯。", target="灯")

    if any(keyword in normalized_text for keyword in ("关灯", "关闭灯")):
        return _build_command("turn_off", "好的，正在关闭灯。", target="灯")

    open_match = re.match(r"^(?:打开|开启|开一下)(.+)$", normalized_text)
    if open_match:
        target = open_match.group(1).strip()
        if target and any(hint in target for hint in COMMAND_DEVICE_HINTS):
            return _build_command("turn_on", f"好的，正在打开{target}。", target=target)

    close_match = re.match(r"^(?:关闭|关掉|关一下)(.+)$", normalized_text)
    if close_match:
        target = close_match.group(1).strip()
        if target and any(hint in target for hint in COMMAND_DEVICE_HINTS):
            return _build_command("turn_off", f"好的，正在关闭{target}。", target=target)

    if "闹钟" in normalized_text or normalized_text.startswith(
        ("提醒我", "设置提醒", "设提醒", "设置闹钟", "定个闹钟", "定闹钟")
    ):
        time_match = re.search(r"(\d{1,2})[点时:：](\d{1,2})?", raw_text)
        params = {}
        if time_match:
            params["hour"] = int(time_match.group(1))
            params["minute"] = int(time_match.group(2) or 0)
        return _build_command("set_alarm", "好的，正在为你设置提醒。", params=params)

    return None


def get_role_context_docs(question: str, source_filter: Optional[str]) -> list:
    if not source_filter:
        return []

    try:
        return qa_system.rag_system.retrieve_and_merge(
            question,
            source_filter=source_filter,
            strategy="直接检索",
            enable_query_rewrite=False,
            enable_rerank=False,
        )
    except Exception as e:
        logger.error(f"retrieve role context failed: {e}", exc_info=True)
        return []


def has_role_context(question: str, source_filter: Optional[str]) -> bool:
    if not source_filter:
        return True
    return bool(get_role_context_docs(question, source_filter))


def _role_knowledge_base_dir(source_filter: Optional[str]) -> Optional[Path]:
    role = role_store.get_role(source_filter)
    if not role or not role.get("knowledge_base_dir"):
        return None
    return Path(role["knowledge_base_dir"]).resolve()


def _clean_asset_ref(asset_ref: str) -> str:
    cleaned = urllib.parse.unquote((asset_ref or "").strip())
    cleaned = cleaned.split("#", 1)[0].split("?", 1)[0].strip().strip("<>").strip("'\"")
    if " " in cleaned and not cleaned.startswith(("http://", "https://")):
        cleaned = cleaned.split(" ", 1)[0]
    return cleaned.replace("\\", "/").lstrip("/")


def _resolve_role_asset_relative_path(source_filter: Optional[str], asset_ref: str) -> Optional[str]:
    kb_dir = _role_knowledge_base_dir(source_filter)
    cleaned_ref = _clean_asset_ref(asset_ref)
    if not kb_dir or not cleaned_ref:
        return None

    direct_candidate = (kb_dir / cleaned_ref).resolve()
    if direct_candidate.is_file() and str(direct_candidate).startswith(str(kb_dir)):
        return str(direct_candidate.relative_to(kb_dir)).replace("\\", "/")

    basename = Path(cleaned_ref).name
    if not basename:
        return None

    for candidate in kb_dir.rglob(basename):
        resolved = candidate.resolve()
        if resolved.is_file() and str(resolved).startswith(str(kb_dir)):
            return str(resolved.relative_to(kb_dir)).replace("\\", "/")

    return None


def _build_role_asset_url(base_url: str, source_filter: str, asset_path: str) -> str:
    encoded_role = urllib.parse.quote(source_filter, safe="")
    encoded_asset_path = urllib.parse.quote(asset_path.replace("\\", "/"), safe="/")
    return f"{base_url}/kb-assets/{encoded_role}/{encoded_asset_path}"


def _extract_image_refs(text: str) -> list[str]:
    refs = []
    refs.extend(IMAGE_MARKDOWN_PATTERN.findall(text or ""))
    refs.extend(HTML_IMAGE_PATTERN.findall(text or ""))
    return [_clean_asset_ref(ref) for ref in refs if _clean_asset_ref(ref)]


def extract_context_images_from_docs(docs: list, source_filter: Optional[str], base_url: Optional[str]) -> list[str]:
    if not docs or not source_filter or not base_url:
        return []

    images = []
    seen = set()
    for doc in docs:
        texts = [getattr(doc, "page_content", ""), doc.metadata.get("parent_content", "")]
        for text in texts:
            for ref in _extract_image_refs(text):
                if ref.startswith(("http://", "https://")):
                    image_url = ref
                elif ref.startswith("/"):
                    image_url = f"{base_url}{ref}"
                else:
                    relative_path = _resolve_role_asset_relative_path(source_filter, ref)
                    if not relative_path:
                        continue
                    image_url = _build_role_asset_url(base_url, source_filter, relative_path)

                if image_url not in seen:
                    seen.add(image_url)
                    images.append(image_url)
    return images


def build_greeting_response(intent: str, source_filter: Optional[str], question: Optional[str] = None) -> str:
    """
    根据用户意图和角色过滤器构建问候语响应
    
    Args:
        intent: 用户意图类型 (hello/identity/online/capability)
        source_filter: 角色知识库过滤条件
    
    Returns:
        str: 构建好的问候语文本
    """
    profile = get_subject_profile(source_filter)
    subject_name = profile["display_name"]
    teacher_role = profile["teacher_role"]
    language = detect_response_language(question)

    if source_filter:
        if intent == "identity":
            return localized_text(
                "greeting_identity_role",
                language,
                teacher_role=teacher_role,
                subject_name=subject_name,
            )
        if intent == "hello":
            return localized_text(
                "greeting_hello_role",
                language,
                teacher_role=teacher_role,
                subject_name=subject_name,
            )
        if intent == "online":
            return localized_text(
                "greeting_online_role",
                language,
                teacher_role=teacher_role,
                subject_name=subject_name,
            )
        if intent == "capability":
            return localized_text(
                "greeting_capability_role",
                language,
                teacher_role=teacher_role,
                subject_name=subject_name,
            )

    if intent == "identity":
        return localized_text("greeting_identity_general", language)
    if intent == "hello":
        return localized_text("greeting_hello_general", language)
    if intent == "online":
        return localized_text("greeting_online_general", language)
    if intent == "capability":
        return localized_text("greeting_capability_general", language)
    return localized_text("greeting_default_general", language)


def check_greeting(query: str, source_filter: Optional[str] = None) -> Optional[str]:
    """
    检查用户输入是否为问候语或简单询问
    
    Args:
        query: 用户输入的查询文本
        source_filter: 角色知识库过滤条件
    
    Returns:
        Optional[str]: 如果是问候语则返回对应的回复，否则返回 None
    """
    raw_query = (query or "").strip()
    query_text = normalize_question(raw_query)
    if not query_text and re.fullmatch(r"hey\s*,?\s*andy", raw_query, re.IGNORECASE):
        query_text = "hey andy"
    for pattern_info in GREETING_PATTERNS:
        if re.match(pattern_info["pattern"], query_text, re.IGNORECASE):
            if source_filter and pattern_info["intent"] in {"identity", "capability"}:
                return None
            return build_greeting_response(pattern_info["intent"], source_filter, query)
    return None


def get_role_sources_payload():
    """
    获取所有角色及其关联的知识库信息
    
    Returns:
        dict: 包含角色列表、知识库源和配置信息的字典
    """
    roles = role_store.list_roles()
    return {
        "sources": [role["key"] for role in roles],
        "profiles": list_subject_profiles(),
        "roles": roles,
    }


def save_upload_files(role_key: str, uploads: list[UploadFile]) -> tuple[list[dict], int]:
    """
    保存上传的文件到指定角色的知识库目录，并处理文档切片和向量化
    
    Args:
        role_key: 角色的唯一标识符
        uploads: 上传的文件列表
    
    Returns:
        tuple[list[dict], int]: 已保存文件信息列表和生成的文本块数量
    
    Raises:
        HTTPException: 当角色不存在、无文件或文件格式不支持时抛出异常
    """
    role = role_store.get_role(role_key)
    if not role:
        raise HTTPException(status_code=404, detail="角色不存在")

    if not uploads:
        raise HTTPException(status_code=400, detail="请至少上传一个文件")

    knowledge_base_dir = Path(role["knowledge_base_dir"])
    knowledge_base_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    uploaded_files = []

    for upload in uploads:
        filename = Path(upload.filename or "").name
        suffix = Path(filename).suffix.lower()
        if not filename or suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型: {filename or 'unknown'}",
            )

        target_path = knowledge_base_dir / filename
        if target_path.exists():
            timestamp = int(time.time() * 1000)
            target_path = knowledge_base_dir / f"{target_path.stem}_{timestamp}{target_path.suffix}"

        with target_path.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)
        upload.file.close()

        saved_paths.append(str(target_path))
        uploaded_files.append({"name": target_path.name, "path": str(target_path)})

    chunks = process_uploaded_files(saved_paths, role["key"])
    if chunks:
        qa_system.vector_store.add_documents(chunks)

    return uploaded_files, len(chunks)


@app.get("/")
async def read_root():
    """
    提供前端首页 HTML 文件
    
    Returns:
        FileResponse: 静态 index.html 文件
    """
    return FileResponse("static/index.html")


@app.post("/api/create_session")
async def create_session():
    """
    创建新的问答会话
    
    Returns:
        dict: 包含新生成的 session_id 的字典
    """
    return qa_system.create_session()


@app.get("/api/sessions")
async def get_sessions():
    """
    获取所有历史会话列表
    
    Returns:
        dict: 包含会话列表的字典
    
    Raises:
        HTTPException: 当获取会话失败时抛出 500 错误
    """
    try:
        return {"sessions": qa_system.list_sessions()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取会话列表失败：{str(e)}")


@app.get("/api/roles")
async def get_roles():
    """
    获取所有可用的角色列表
    
    Returns:
        dict: 包含角色列表的字典
    """
    return {"roles": role_store.list_roles()}


@app.get("/api/roles/default-system-prompt")
async def get_default_system_prompt(name: Optional[str] = None):
    """
    生成角色默认系统提示词模板

    Args:
        name: 角色展示名称，空值时使用通用占位名称

    Returns:
        dict: 默认系统提示词
    """
    display_name = (name or "该角色").strip() or "该角色"
    return {"system_prompt": build_default_role_system_prompt(display_name)}


@app.post("/api/roles")
async def create_role(role_request: RoleCreateRequest):
    """
    创建新的角色及其知识库目录
    
    Args:
        role_request: 包含角色名称和语音 ID 的请求对象
    
    Returns:
        dict: 创建成功的角色信息
    
    Raises:
        HTTPException: 当角色名重复或参数无效时抛出 400 错误
    """
    try:
        role = role_store.create_role(
            role_request.name,
            role_request.voice_id,
            system_prompt=role_request.system_prompt,
        )
        return {"role": role}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"创建角色失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="创建角色失败")


@app.get("/api/roles/{role_key}")
async def get_role(role_key: str):
    """
    获取指定角色配置

    Args:
        role_key: 角色标识符

    Returns:
        dict: 角色配置
    """
    role = role_store.get_role(role_key)
    if not role:
        raise HTTPException(status_code=404, detail="角色不存在")
    return {"role": role}


@app.put("/api/roles/{role_key}")
async def update_role(role_key: str, role_request: RoleUpdateRequest):
    """
    更新角色展示名称、语音和系统提示词，不修改角色 key

    Args:
        role_key: 角色标识符
        role_request: 可更新字段

    Returns:
        dict: 更新后的角色配置
    """
    try:
        role = role_store.update_role(
            role_key,
            display_name=role_request.display_name,
            voice_id=role_request.voice_id,
            system_prompt=role_request.system_prompt,
        )
        if not role:
            raise HTTPException(status_code=404, detail="角色不存在")
        return {"role": role}
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"更新角色失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="更新角色失败")


@app.delete("/api/roles/{role_key}")
async def delete_role(role_key: str):
    """
    删除指定角色及其向量数据库中的所有相关文档
    
    Args:
        role_key: 要删除的角色标识符
    
    Returns:
        dict: 包含删除状态、角色信息和删除的文本块数量
    
    Raises:
        HTTPException: 当角色不存在或删除向量数据失败时抛出异常
    """
    role = role_store.get_role(role_key)
    if not role:
        raise HTTPException(status_code=404, detail="角色不存在")

    deleted_chunks = 0
    try:
        deleted_chunks = qa_system.vector_store.delete_documents_by_source(role_key)
    except Exception as e:
        logger.error(f"删除角色向量数据失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="删除角色向量数据失败")

    deleted_role = role_store.delete_role(role_key)
    return {
        "status": "success",
        "role": deleted_role,
        "deleted_chunks": deleted_chunks,
    }


@app.get("/api/roles/{role_key}/documents")
async def get_role_documents(role_key: str):
    """
    获取指定角色知识库中的所有文档列表
    
    Args:
        role_key: 角色标识符
    
    Returns:
        dict: 包含角色信息和文件列表的字典
    
    Raises:
        HTTPException: 当角色不存在时抛出 404 错误
    """
    role = role_store.get_role(role_key)
    if not role:
        raise HTTPException(status_code=404, detail="角色不存在")
    return {
        "role": role,
        "files": role_store.list_role_files(role_key),
    }


@app.post("/api/roles/{role_key}/upload")
async def upload_role_documents(role_key: str, files: list[UploadFile] = File(...)):
    """
    上传文档到指定角色的知识库，并自动进行文档处理和向量化
    
    Args:
        role_key: 目标角色标识符
        files: 上传的文件列表
    
    Returns:
        dict: 包含角色信息、已上传文件列表和生成的文本块数量
    """
    uploaded_files, chunk_count = save_upload_files(role_key, files)
    return {
        "role": role_store.get_role(role_key),
        "uploaded_files": uploaded_files,
        "chunk_count": chunk_count,
    }


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    """
    删除指定的会话及其历史记录
    
    Args:
        session_id: 要删除的会话 ID
    
    Returns:
        dict: 删除成功状态消息
    
    Raises:
        HTTPException: 当删除失败时抛出 500 错误
    """
    success = qa_system.delete_session(session_id)
    if success:
        return {"status": "success", "message": "会话已删除"}
    raise HTTPException(status_code=500, detail="删除会话失败")


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """
    获取指定会话的历史对话记录
    
    Args:
        session_id: 会话 ID
    
    Returns:
        dict: 包含会话 ID 和历史记录的字典
    
    Raises:
        HTTPException: 当获取失败时抛出 500 错误
    """
    try:
        history = qa_system.get_session_history(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取历史记录失败：{str(e)}")


@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    """
    清空指定会话的所有历史对话记录
    
    Args:
        session_id: 会话 ID
    
    Returns:
        dict: 清除成功状态消息
    
    Raises:
        HTTPException: 当清除失败时抛出 500 错误
    """
    success = qa_system.clear_session_history(session_id)
    if success:
        return {"status": "success", "message": "历史记录已清除"}
    raise HTTPException(status_code=500, detail="清除历史记录失败")


@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    执行智能问答查询（非流式响应）
    
    处理流程：
    1. 检查是否为问候语，是则直接返回预设回复
    2. 如果有角色过滤，提示使用 WebSocket 流式接口
    3. 尝试 BM25 搜索，如果命中则直接返回
    4. 如果需要 RAG，提示使用 WebSocket 流式接口
    
    Args:
        request: 包含查询文本、角色过滤和会话 ID 的请求对象
    
    Returns:
        QueryResponse: 包含答案、会话信息和处理时间的响应对象
    """
    start_time = time.time()
    session_id = request.session_id or str(uuid.uuid4())
    source_filter = resolve_source_filter(request.source_filter)
    query_text = strip_english_wake_word_prefix(request.query)
    qa_system.create_session(session_id)

    prepared = _compat_prepare_result(query_text, session_id, source_filter, location=request.location)
    if not prepared["need_rag"]:
        return {
            "answer": prepared["answer"],
            "is_streaming": False,
            "role_profile": get_subject_profile(source_filter),
            "session_id": session_id,
            "processing_time": time.time() - start_time,
        }

    if source_filter:
        return {
            "answer": localized_text("use_websocket", detect_response_language(query_text)),
            "is_streaming": True,
            "role_profile": get_subject_profile(source_filter),
            "session_id": session_id,
            "processing_time": time.time() - start_time,
        }

    return {
            "answer": localized_text("use_websocket", detect_response_language(query_text)),
            "is_streaming": True,
            "role_profile": get_subject_profile(source_filter),
            "session_id": session_id,
            "processing_time": time.time() - start_time,
        }



@app.post("/api/tts")
async def synthesize_tts(request: TTSRequest, http_request: Request):
    """
    将文本转换为语音（使用阿里云 TTS 服务）
    
    Args:
        request: 包含文本内容和语音 ID 的请求对象
    
    Returns:
        dict: 包含音频 URL 和角色配置的字典
    
    Raises:
        HTTPException: 当文本为空或 TTS 调用失败时抛出异常
    """
    if not request.text or not request.text.strip():
        language = detect_response_language(None, http_request.headers.get("accept-language"))
        raise HTTPException(status_code=400, detail=localized_text("empty_text", language))

    source_filter = resolve_source_filter(request.source_filter)
    profile = get_subject_profile(source_filter)
    voice_id = request.voice_id or profile["voice_id"]

    try:
        result = tts_service.synthesize(request.text.strip(), voice_id)
        return {
            **result,
            "role_profile": profile,
        }
    except Exception as e:
        logger.error(f"阿里云 TTS 调用失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={
                "message": str(e),
                "voice_id": voice_id,
                "role_profile": profile,
            },
        )


@app.get("/kb-assets/{role_key}/{asset_path:path}")
async def compat_role_asset(role_key: str, asset_path: str):
    kb_dir = _role_knowledge_base_dir(role_key)
    if not kb_dir:
        raise HTTPException(status_code=404, detail="角色知识库不存在")

    cleaned_path = _clean_asset_ref(asset_path)
    resolved_path = (kb_dir / cleaned_path).resolve()
    if not cleaned_path or not resolved_path.is_file() or not str(resolved_path).startswith(str(kb_dir)):
        raise HTTPException(status_code=404, detail="知识库资源不存在")

    media_type = mimetypes.guess_type(str(resolved_path))[0] or "application/octet-stream"
    return FileResponse(path=resolved_path, media_type=media_type)

def _compat_question(data: dict) -> str:
    """
    从兼容模式的请求数据中提取问题文本
    
    支持多种字段名：chatInput、query、text、message
    
    Args:
        data: 请求数据字典
    
    Returns:
        str: 提取的问题文本（已去除首尾空格）
    """
    raw_question = (
        data.get("chatInput")
        or data.get("q")
        or data.get("query")
        or data.get("text")
        or data.get("message")
        or ""
    ).strip()
    return strip_english_wake_word_prefix(raw_question)


def _compat_session_id(data: dict) -> str:
    """
    从兼容模式的请求数据中提取会话 ID
    
    如果未提供则自动生成 UUID
    
    Args:
        data: 请求数据字典
    
    Returns:
        str: 会话 ID
    """
    return data.get("session_id") or data.get("sessionId") or str(uuid.uuid4())


def _compat_user_id(data: dict) -> str:
    return data.get("user_id") or data.get("userId") or "default"


def _compat_source_filter(data: dict) -> Optional[str]:
    """
    从兼容模式的请求数据中提取角色过滤器
    
    Args:
        data: 请求数据字典
    
    Returns:
        Optional[str]: 角色过滤器值，不存在则返回 None
    """
    return resolve_source_filter(data.get("source_filter"))


async def _compat_request_payload(request: Request) -> tuple[dict, str, str, Optional[str], Optional[LocationPayload]]:
    """
    解析兼容模式的 HTTP 请求体，提取关键字段
    
    Args:
        request: FastAPI Request 对象
    
    Returns:
        tuple: 包含原始数据、问题文本、会话 ID 和角色过滤器的元组
    """
    try:
        body = await request.json()
    except Exception:
        body = {}
    question = _compat_question(body)
    session_id = _compat_session_id(body)
    source_filter = _compat_source_filter(body)
    location = _compat_location(body)
    return body, question, session_id, source_filter, location


def _compat_query_payload(request: Request) -> tuple[dict, str, str, Optional[str], Optional[LocationPayload]]:
    query_params = dict(request.query_params)
    question = _compat_question(query_params)
    session_id = _compat_session_id(query_params)
    source_filter = _compat_source_filter(query_params)
    location = _compat_location(query_params)
    return query_params, question, session_id, source_filter, location


def _sse(data: dict) -> str:
    """
    将数据格式化为 Server-Sent Events (SSE) 格式
    
    Args:
        data: 要发送的数据字典
    
    Returns:
        str: SSE 格式的字符串（data: {...}\n\n）
    """
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _request_base_url(request: Request) -> str:
    return str(request.base_url).rstrip("/")


def _websocket_base_url(websocket: WebSocket) -> str:
    scheme = "https" if websocket.url.scheme == "wss" else "http"
    host = websocket.headers.get("host") or websocket.url.netloc
    return f"{scheme}://{host}".rstrip("/")


def _effective_source_filter_for_query(
    question: str,
    source_filter: Optional[str],
) -> Optional[str]:
    if source_filter:
        return source_filter

    try:
        query_category = qa_system.rag_system.query_classifier.predict_category(question)
        logger.info(
            f"compat request classified as {query_category} for source_filter={source_filter}"
        )
    except Exception as e:
        logger.error(f"compat query classify failed: {e}", exc_info=True)

    return None


def _compat_prepare_result(
    question: str,
    session_id: str,
    source_filter: Optional[str],
    location: Optional[LocationPayload] = None,
    base_url: Optional[str] = None,
) -> dict:
    qa_system.create_session(session_id)

    command_result = parse_command(question)
    if command_result:
        answer = command_result["response"]
        qa_system.update_session_history(session_id, question, answer)
        return {
            "answer": answer,
            "need_rag": False,
            "source": "command",
            "type": "command",
            "images": [],
            "command": command_result,
            "effective_source_filter": source_filter,
        }

    greeting_response = check_greeting(question, source_filter)
    if greeting_response:
        qa_system.update_session_history(session_id, question, greeting_response)
        return {
            "answer": greeting_response,
            "need_rag": False,
            "source": "knowledge",
            "type": "chat",
            "images": [],
            "command": None,
            "effective_source_filter": source_filter,
        }

    realtime_answer = _build_realtime_answer(question, location)
    if realtime_answer:
        qa_system.update_session_history(session_id, question, realtime_answer)
        return {
            "answer": realtime_answer,
            "need_rag": False,
            "source": "web_search",
            "type": "chat",
            "images": [],
            "command": None,
            "effective_source_filter": source_filter,
        }

    effective_source_filter = _effective_source_filter_for_query(question, source_filter)

    if source_filter and effective_source_filter is None:
        return {
            "answer": None,
            "need_rag": True,
            "source": "ai",
            "type": "chat",
            "images": [],
            "command": None,
            "effective_source_filter": None,
        }

    if source_filter:
        return {
            "answer": None,
            "need_rag": True,
            "source": "ai",
            "type": "chat",
            "images": [],
            "command": None,
            "effective_source_filter": source_filter,
        }

    return {
        "answer": None,
        "need_rag": True,
        "source": "ai",
        "type": "chat",
        "images": [],
        "command": None,
        "effective_source_filter": effective_source_filter,
    }


async def _stream_text(
    answer: str,
    source: str = "ai",
    delay: float = 0.03,
    images: Optional[list[str]] = None,
    done_type: str = "chat",
    extra_done: Optional[dict] = None,
):
    """
    逐字符流式输出文本（用于 SSE 响应）
    
    Args:
        answer: 要输出的完整文本
        source: 数据来源标识（默认 "ai"）
        delay: 每个字符之间的延迟时间（秒）
    
    Yields:
        str: SSE 格式的数据块
    """
    if images:
        yield _sse({"images": images, "type": "images"})
    for ch in answer:
        yield _sse({"content": ch, "source": source})
        await asyncio.sleep(delay)
    done_payload = dict(extra_done or {})
    if images:
        done_payload["images"] = images
    yield _sse(build_done_event(source, text=answer, event_type=done_type, extra=done_payload))


def _compat_prepare_answer(
    question: str, session_id: str, source_filter: Optional[str]
) -> tuple[Optional[str], bool, str]:
    """
    准备问答响应，判断是否需要使用 RAG 检索增强生成
    
    处理逻辑：
    1. 检查是否为问候语
    2. 如果有角色过滤，标记为需要 RAG
    3. 尝试 BM25 搜索，命中则直接返回
    4. 否则标记为需要 RAG
    
    Args:
        question: 用户问题
        session_id: 会话 ID
        source_filter: 角色过滤器
    
    Returns:
        tuple: (答案文本或None, 是否需要RAG, 数据来源标识)
    """
    prepared = _compat_prepare_result(question, session_id, source_filter, location=None)
    return prepared["answer"], prepared["need_rag"], prepared["source"]


@app.get("/status")
async def compat_status():
    """
    兼容模式：检查服务状态
    
    Returns:
        dict: 服务状态信息
    """
    return {"status": "ok", "service": "integrated_qa_system"}


@app.post("/chat")
async def compat_chat(request: Request):
    """
    兼容模式：非流式聊天接口
    
    支持多种请求字段格式，返回完整的 AI 回复
    
    Args:
        request: HTTP 请求对象
    
    Returns:
        dict: 包含成功状态、回复内容、来源和会话 ID 的字典
    
    Raises:
        HTTPException: 当问题为空或处理出错时抛出异常
    """
    body, question, session_id, source_filter, location = await _compat_request_payload(request)
    user_id = _compat_user_id(body)

    if not question:
        language = detect_response_language(None, request.headers.get("accept-language"))
        raise HTTPException(status_code=400, detail=localized_text("empty_question", language))

    prepared = _compat_prepare_result(
        question,
        session_id,
        source_filter,
        location=location,
        base_url=_request_base_url(request),
    )
    if not prepared["need_rag"]:
        payload = {
            "success": True,
            "type": prepared["type"],
            "output": prepared["answer"],
            "source": prepared["source"],
            "session_id": session_id,
            "emotion": dict(DEFAULT_EMOTION),
        }
        if prepared["images"]:
            payload["images"] = prepared["images"]
        if prepared["command"]:
            payload.update(
                {
                    "command": prepared["command"]["command"],
                    "target": prepared["command"]["target"],
                    "params": prepared["command"]["params"],
                }
            )
        return payload

    full_text = ""
    try:
        for token, is_complete in qa_system.query(
            question,
            source_filter=prepared.get("effective_source_filter", source_filter),
            session_id=session_id,
            user_id=user_id,
        ):
            if token:
                full_text += token
            if is_complete:
                break

        payload = {
            "success": True,
            "type": "chat",
            "output": full_text,
            "source": "ai",
            "session_id": session_id,
            "emotion": dict(DEFAULT_EMOTION),
        }
        if prepared["images"]:
            payload["images"] = prepared["images"]
        return payload
    except Exception as e:
        logger.error(f"compat /chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chat")
async def compat_chat_get(request: Request):
    query_params, question, session_id, source_filter, location = _compat_query_payload(request)
    user_id = _compat_user_id(query_params)

    if not question:
        language = detect_response_language(None, request.headers.get("accept-language"))
        raise HTTPException(status_code=400, detail=localized_text("empty_question", language))

    prepared = _compat_prepare_result(
        question,
        session_id,
        source_filter,
        location=location,
        base_url=_request_base_url(request),
    )
    if not prepared["need_rag"]:
        payload = {
            "success": True,
            "type": prepared["type"],
            "output": prepared["answer"],
            "source": prepared["source"],
            "session_id": session_id,
            "emotion": dict(DEFAULT_EMOTION),
        }
        if prepared["images"]:
            payload["images"] = prepared["images"]
        if prepared["command"]:
            payload.update(
                {
                    "command": prepared["command"]["command"],
                    "target": prepared["command"]["target"],
                    "params": prepared["command"]["params"],
                }
            )
        return payload

    full_text = ""
    try:
        for token, is_complete in qa_system.query(
            question,
            source_filter=prepared.get("effective_source_filter", source_filter),
            session_id=session_id,
            user_id=user_id,
        ):
            if token:
                full_text += token
            if is_complete:
                break

        payload = {
            "success": True,
            "type": "chat",
            "output": full_text,
            "source": "ai",
            "session_id": session_id,
            "emotion": dict(DEFAULT_EMOTION),
        }
        if prepared["images"]:
            payload["images"] = prepared["images"]
        return payload
    except Exception as e:
        logger.error(f"compat GET /chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat-stream")
async def compat_chat_stream(request: Request):
    """
    兼容模式：流式聊天接口（Server-Sent Events）
    
    逐字返回 AI 生成的回复，提供更好的用户体验
    
    Args:
        request: HTTP 请求对象
    
    Returns:
        StreamingResponse: SSE 格式的流式响应
    
    Raises:
        HTTPException: 当问题为空时抛出 400 错误
    """
    body, question, session_id, source_filter, location = await _compat_request_payload(request)
    user_id = _compat_user_id(body)

    if not question:
        language = detect_response_language(None, request.headers.get("accept-language"))
        raise HTTPException(status_code=400, detail=localized_text("empty_question", language))

    async def event_gen():
        prepared = _compat_prepare_result(
            question,
            session_id,
            source_filter,
            location=location,
            base_url=_request_base_url(request),
        )
        if not prepared["need_rag"]:
            extra_done = None
            if prepared["command"]:
                extra_done = {
                    "command": prepared["command"]["command"],
                    "target": prepared["command"]["target"],
                    "params": prepared["command"]["params"],
                }
            async for chunk in _stream_text(
                prepared["answer"] or "",
                source=prepared["source"],
                images=prepared["images"],
                done_type=prepared["type"],
                extra_done=extra_done,
            ):
                yield chunk
            return

        full_text = ""
        try:
            if prepared["images"]:
                yield _sse({"images": prepared["images"], "type": "images"})
            for token, is_complete in qa_system.query(
                question,
                source_filter=prepared.get("effective_source_filter", source_filter),
                session_id=session_id,
                user_id=user_id,
            ):
                if token:
                    full_text += token
                    yield _sse({"content": token, "source": "ai"})
                    await asyncio.sleep(0.01)

                if is_complete:
                    done_extra = {"images": prepared["images"]} if prepared["images"] else None
                    yield _sse(
                        build_done_event(
                            "ai",
                            text=full_text,
                            agent=qa_system.config.LLM_MODEL,
                            extra=done_extra,
                        )
                    )
                    break

        except Exception as e:
            logger.error(f"compat /chat-stream error: {e}", exc_info=True)
            yield _sse({"error": str(e), "done": True})

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Access-Control-Allow-Origin": "*",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/chat-stream")
async def compat_chat_stream_get(request: Request):
    query_params, question, session_id, source_filter, location = _compat_query_payload(request)
    user_id = _compat_user_id(query_params)

    if not question:
        language = detect_response_language(None, request.headers.get("accept-language"))
        raise HTTPException(status_code=400, detail=localized_text("empty_question", language))

    async def event_gen():
        prepared = _compat_prepare_result(
            question,
            session_id,
            source_filter,
            location=location,
            base_url=_request_base_url(request),
        )
        if not prepared["need_rag"]:
            extra_done = None
            if prepared["command"]:
                extra_done = {
                    "command": prepared["command"]["command"],
                    "target": prepared["command"]["target"],
                    "params": prepared["command"]["params"],
                }
            async for chunk in _stream_text(
                prepared["answer"] or "",
                source=prepared["source"],
                images=prepared["images"],
                done_type=prepared["type"],
                extra_done=extra_done,
            ):
                yield chunk
            return

        full_text = ""
        try:
            if prepared["images"]:
                yield _sse({"images": prepared["images"], "type": "images"})
            for token, is_complete in qa_system.query(
                question,
                source_filter=prepared.get("effective_source_filter", source_filter),
                session_id=session_id,
                user_id=user_id,
            ):
                if token:
                    full_text += token
                    yield _sse({"content": token, "source": "ai"})
                    await asyncio.sleep(0.01)

                if is_complete:
                    done_extra = {"images": prepared["images"]} if prepared["images"] else None
                    yield _sse(
                        build_done_event(
                            "ai",
                            text=full_text,
                            agent=qa_system.config.LLM_MODEL,
                            extra=done_extra,
                        )
                    )
                    break

        except Exception as e:
            logger.error(f"compat GET /chat-stream error: {e}", exc_info=True)
            yield _sse({"error": str(e), "done": True})

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Access-Control-Allow-Origin": "*",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/faq/questions")
async def compat_faq_questions():
    """
    兼容模式：获取常见问题列表
    
    Returns:
        dict: 包含成功状态和问题列表的字典
    """
    return {
        "success": True,
        "questions": FAQ_QUESTIONS,
    }


@app.get("/apk/check")
async def compat_apk_check(request: Request):
    """
    兼容模式：检查 APK 更新状态
    
    当前始终返回无更新状态
    
    Returns:
        dict: APK 版本检查信息
    """
    language = detect_response_language(None, request.headers.get("accept-language"))
    return {
        "success": True,
        "has_update": False,
        "hasUpdate": False,
        "need_update": False,
        "version_code": "",
        "version_name": "",
        "download_url": "",
        "message": localized_text("apk_latest", language),
    }


@app.post("/shutdown")
async def compat_shutdown(request: Request):
    """
    兼容模式：关机接口（仅返回响应，不执行真实关机）
    
    Returns:
        dict: 关机操作状态信息
    """
    language = detect_response_language(None, request.headers.get("accept-language"))
    return {
        "success": True,
        "action": "shutdown",
        "executed": False,
        "message": localized_text("shutdown_compat", language),
    }


@app.post("/reboot")
async def compat_reboot(request: Request):
    """
    兼容模式：重启接口（仅返回响应，不执行真实重启）
    
    Returns:
        dict: 重启操作状态信息
    """
    language = detect_response_language(None, request.headers.get("accept-language"))
    return {
        "success": True,
        "action": "reboot",
        "executed": False,
        "message": localized_text("reboot_compat", language),
    }



@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket 流式问答接口
    
    支持实时双向通信，逐字返回 AI 生成的回复
    
    消息格式：
    - 客户端发送: {"query": "问题", "source_filter": "角色", "session_id": "会话ID"}
    - 服务端返回: 
      * type: "start" - 开始响应
      * type: "token" - 文本片段
      * type: "end" - 响应结束
      * type: "error" - 错误信息
    
    Args:
        websocket: WebSocket 连接对象
    """
    await websocket.accept()
    try:
        while True:
            request_data = json.loads(await websocket.receive_text())
            raw_query = request_data.get("query")
            query = strip_english_wake_word_prefix(raw_query)
            source_filter = resolve_source_filter(request_data.get("source_filter"))
            session_id = request_data.get("session_id", str(uuid.uuid4()))
            user_id = _compat_user_id(request_data)
            start_time = time.time()
            qa_system.create_session(session_id)
            language = detect_response_language(raw_query, websocket.headers.get("accept-language"))

            if not raw_query or not str(raw_query).strip():
                await websocket.send_json(
                    {
                        "type": "error",
                        "error": localized_text("empty_question", language),
                        "session_id": session_id,
                    }
                )
                continue

            await websocket.send_json(
                {
                    "type": "start",
                    "session_id": session_id,
                    "role_profile": get_subject_profile(source_filter),
                }
            )

            prepared = _compat_prepare_result(
                query,
                session_id,
                source_filter,
                location=_compat_location(request_data),
                base_url=_websocket_base_url(websocket),
            )
            if not prepared["need_rag"]:
                await websocket.send_json(
                    {
                        "type": "token",
                        "token": prepared["answer"],
                        "session_id": session_id,
                        "source": prepared["source"],
                    }
                )
                await websocket.send_json(
                    {
                        "type": "end",
                        "session_id": session_id,
                        "is_complete": True,
                        "processing_time": time.time() - start_time,
                        "source": prepared["source"],
                        "response_type": prepared["type"],
                        "emotion": dict(DEFAULT_EMOTION),
                        "images": prepared["images"],
                        "command": prepared["command"]["command"] if prepared["command"] else None,
                        "target": prepared["command"]["target"] if prepared["command"] else "",
                        "params": prepared["command"]["params"] if prepared["command"] else {},
                    }
                )
                continue

            try:
                if prepared["images"]:
                    await websocket.send_json(
                        {"type": "images", "images": prepared["images"], "session_id": session_id}
                    )
                for token, is_complete in qa_system.query(
                    query,
                    source_filter=prepared.get("effective_source_filter", source_filter),
                    session_id=session_id,
                    user_id=user_id,
                ):
                    if token:
                        await websocket.send_json(
                            {"type": "token", "token": token, "session_id": session_id}
                        )
                    if is_complete:
                        await websocket.send_json(
                            {
                                "type": "end",
                                "session_id": session_id,
                                "is_complete": True,
                                "processing_time": time.time() - start_time,
                                "source": "ai",
                                "response_type": "chat",
                                "emotion": dict(DEFAULT_EMOTION),
                                "images": prepared["images"],
                            }
                        )
                        break
                    await asyncio.sleep(0.01)
            except Exception as e:
                logger.error(f"处理查询时发生错误: {e}", exc_info=True)
                await websocket.send_json({"type": "error", "error": str(e)})
    except WebSocketDisconnect as e:
        logger.info(f"WebSocket disconnected: code={e.code}, reason={e.reason}")
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}", exc_info=True)
        if websocket.client_state == websocket.client_state.CONNECTED:
            await websocket.send_json({"type": "error", "error": str(e)})
    finally:
        try:
            if websocket.client_state == websocket.client_state.CONNECTED:
                await websocket.close()
        except Exception as e:
            logger.error(f"Error closing WebSocket: {str(e)}")


@app.get("/health")
async def health_check():
    """
    健康检查接口（用于负载均衡器或服务监控）
    
    Returns:
        dict: 服务健康状态
    """
    return {"status": "healthy"}


@app.get("/api/sources")
async def get_sources():
    """
    获取所有角色知识库源信息
    
    Returns:
        dict: 包含知识库源列表、角色配置和档案信息的字典
    """
    return get_role_sources_payload()


if __name__ == "__main__":
    import uvicorn

    logger.info("开始启动 Uvicorn 服务...")
    uvicorn.run(app, host="localhost", port=DEFAULT_SERVICE_PORT, reload=False)
