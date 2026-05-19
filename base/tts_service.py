import json
from typing import Any, Dict

import requests

from base import logger
from base.config import Config


class AliyunTTSService:
    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.endpoint = (
            f"{self.config.DASHSCOPE_TTS_BASE_URL.rstrip('/')}"
            "/services/aigc/multimodal-generation/generation"
        )
        self.timeout = 60
        self.session = requests.Session()
        self.session.trust_env = False

    def synthesize(self, text: str, voice_id: str) -> Dict[str, Any]:
        content = (text or "").strip()
        if not content:
            raise ValueError("TTS 文本不能为空")

        payload = {
            "model": self.config.TTS_MODEL,
            "input": {
                "text": content,
                "voice": voice_id,
                "language_type": "Chinese",
            },
        }
        headers = {
            "Authorization": f"Bearer {self.config.DASHSCOPE_API_KEY}",
            "Content-Type": "application/json",
        }

        try:
            response = self.session.post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"阿里云 TTS 网络请求失败: {exc}") from exc

        try:
            result = response.json()
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"阿里云 TTS 返回了非 JSON 响应，HTTP {response.status_code}"
            ) from exc

        if response.status_code != 200:
            message = result.get("message") or result.get("code") or response.text
            raise RuntimeError(f"阿里云 TTS 请求失败: HTTP {response.status_code}, {message}")

        if result.get("code") or result.get("message"):
            message = result.get("message") or result.get("code") or "未知错误"
            raise RuntimeError(f"阿里云 TTS 合成失败: {message}")

        output = result.get("output") or {}
        audio = output.get("audio") or {}
        audio_url = audio.get("url")
        if not audio_url:
            raise RuntimeError(f"阿里云 TTS 未返回音频地址: {json.dumps(result, ensure_ascii=False)}")

        logger.info(
            "Aliyun TTS synthesized successfully, voice=%s, request_id=%s",
            voice_id,
            result.get("request_id"),
        )
        return {
            "audio_url": audio_url,
            "request_id": result.get("request_id"),
            "voice_id": voice_id,
            "expires_at": audio.get("expires_at"),
            "usage": result.get("usage", {}),
            "model": self.config.TTS_MODEL,
        }
