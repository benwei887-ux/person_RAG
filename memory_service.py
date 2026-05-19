# -*- coding: utf-8 -*-
import hashlib
import json
import time
from typing import Any, Optional

import pymysql
from pymilvus import DataType

from base import Config, logger


SUMMARY_PROMPT_TEMPLATE = """
请将以下历史对话压缩成“会话记忆摘要”。

要求：
1. 保留用户当前目标。
2. 保留已经确认的事实。
3. 保留用户偏好和关键约束。
4. 保留当前任务状态和待办事项。
5. 删除寒暄、重复解释和无关细节。
6. 不要编造历史对话中没有的信息。
7. 控制在 500 中文字以内。

已有摘要：
{old_summary}

新的历史对话：
{old_messages}

请输出更新后的会话摘要。
"""


USER_MEMORY_EXTRACT_PROMPT_TEMPLATE = """
请判断下面这轮对话是否包含值得长期保存的用户记忆。

值得保存的内容包括：
1. 用户长期目标。
2. 用户项目背景。
3. 用户稳定偏好。
4. 用户技术栈。
5. 长期有效的约束。
6. 业务规则或项目规则。

不值得保存的内容包括：
1. 临时问题。
2. 普通闲聊。
3. 一次性报错。
4. 重复信息。
5. 没有未来复用价值的内容。

请严格输出 JSON，不要输出 Markdown，不要输出解释文字。

JSON 格式如下：
{{
  "should_save": true,
  "memory_type": "project",
  "content": "用户正在开发企业级 RAG 知识库问答系统",
  "importance_score": 0.8
}}

如果不值得保存，请输出：
{{
  "should_save": false,
  "memory_type": "",
  "content": "",
  "importance_score": 0
}}

本轮对话：
用户：{user_query}

助手：{assistant_answer}
"""


CHAT_CONTEXT_TEMPLATE = """
你是一个企业知识库智能问答助手。

请根据用户问题、会话上下文、用户长期记忆和知识库检索结果进行回答。

回答要求：
1. 优先回答用户当前问题。
2. 如果最近对话中有指代关系，请结合最近对话理解。
3. 如果长期记忆与当前问题相关，可以适当使用。
4. 如果知识库中没有依据，请说明无法确认，不要编造。
5. 回答要清晰、准确、可执行。

【用户长期记忆】
{user_memories}

【当前会话摘要】
{session_summary}

【最近对话】
{recent_messages}

【知识库检索结果】
{retrieved_docs}

【用户当前问题】
{user_query}
"""


class MemoryService:
    def __init__(self, mysql_client, llm, vector_store=None):
        self.mysql_client = mysql_client
        self.llm = llm
        self.vector_store = vector_store
        self.config = Config()
        self.user_memory_collection = "user_memory"

    def init_tables(self):
        self.mysql_client.cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_message (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                user_id VARCHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                session_id VARCHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                role VARCHAR(20) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                content TEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL,
                INDEX idx_session_created (session_id, created_at),
                INDEX idx_user_session (user_id, session_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        self.mysql_client.cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_summary (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                user_id VARCHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                session_id VARCHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                summary TEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL,
                UNIQUE KEY uk_session (session_id),
                INDEX idx_user_session (user_id, session_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        self.mysql_client.cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_memory (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                user_id VARCHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                memory_type VARCHAR(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                content TEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                importance_score FLOAT NOT NULL DEFAULT 0.5,
                source_session_id VARCHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL,
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL,
                INDEX idx_user_score (user_id, importance_score, updated_at),
                INDEX idx_user_type (user_id, memory_type)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        """)
        self.mysql_client.connection.commit()

    def _collect_llm_text(self, prompt: str) -> str:
        output = self.llm(prompt)
        if isinstance(output, str):
            return output.strip()
        chunks = []
        for token in output:
            if token:
                chunks.append(str(token))
        return "".join(chunks).strip()

    def save_message(self, user_id: str, session_id: str, role: str, content: str):
        if role not in {"user", "assistant"}:
            logger.error("message_save_failed invalid role=%s session_id=%s", role, session_id)
            return
        if not session_id or not content:
            return
        try:
            self.mysql_client.cursor.execute("""
                INSERT INTO chat_message (user_id, session_id, role, content, created_at, updated_at)
                VALUES (%s, %s, %s, %s, NOW(), NOW())
            """, (user_id or "default", session_id, role, content))
            self.mysql_client.connection.commit()
        except Exception as e:
            logger.error("message_save_failed user_id=%s session_id=%s role=%s error=%s", user_id, session_id, role, e)
            try:
                self.mysql_client.connection.rollback()
            except Exception:
                pass

    def get_recent_messages(self, session_id: str, limit: Optional[int] = None) -> list[dict[str, Any]]:
        limit = limit or self.config.RECENT_MESSAGE_LIMIT
        try:
            self.mysql_client.cursor.execute("""
                SELECT id, user_id, session_id, role, content, created_at
                FROM chat_message
                WHERE session_id = %s
                ORDER BY created_at DESC, id DESC
                LIMIT %s
            """, (session_id, limit))
            rows = self.mysql_client.cursor.fetchall()
            messages = [
                {
                    "id": row[0],
                    "user_id": row[1],
                    "session_id": row[2],
                    "role": row[3],
                    "content": row[4],
                    "created_at": row[5],
                }
                for row in rows
            ]
            return messages[::-1]
        except Exception as e:
            logger.error("get_recent_messages_failed session_id=%s error=%s", session_id, e)
            return []

    def get_session_summary(self, session_id: str) -> str:
        try:
            self.mysql_client.cursor.execute(
                "SELECT summary FROM chat_summary WHERE session_id = %s LIMIT 1",
                (session_id,),
            )
            row = self.mysql_client.cursor.fetchone()
            return row[0] if row else ""
        except Exception as e:
            logger.error("get_session_summary_failed session_id=%s error=%s", session_id, e)
            return ""

    def should_update_summary(self, session_id: str) -> bool:
        try:
            self.mysql_client.cursor.execute(
                "SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chat_message WHERE session_id = %s",
                (session_id,),
            )
            count, max_id = self.mysql_client.cursor.fetchone()
            if count <= self.config.SUMMARY_TRIGGER_COUNT:
                return False

            self.mysql_client.cursor.execute(
                "SELECT updated_at FROM chat_summary WHERE session_id = %s LIMIT 1",
                (session_id,),
            )
            row = self.mysql_client.cursor.fetchone()
            if not row:
                return True
            return count % 10 in (0, 1)
        except Exception as e:
            logger.error("should_update_summary_failed session_id=%s error=%s", session_id, e)
            return False

    def get_old_messages_for_summary(self, session_id: str, keep_latest: Optional[int] = None) -> list[dict[str, Any]]:
        keep_latest = keep_latest or self.config.RECENT_MESSAGE_LIMIT
        try:
            self.mysql_client.cursor.execute("""
                SELECT id, role, content, created_at
                FROM chat_message
                WHERE session_id = %s
                ORDER BY created_at ASC, id ASC
            """, (session_id,))
            rows = self.mysql_client.cursor.fetchall()
            old_rows = rows[:-keep_latest] if len(rows) > keep_latest else []
            return [{"id": row[0], "role": row[1], "content": row[2], "created_at": row[3]} for row in old_rows]
        except Exception as e:
            logger.error("get_old_messages_for_summary_failed session_id=%s error=%s", session_id, e)
            return []

    def update_session_summary(self, user_id: str, session_id: str):
        try:
            old_summary = self.get_session_summary(session_id)
            old_messages = self.get_old_messages_for_summary(session_id)
            if not old_messages:
                return
            prompt = SUMMARY_PROMPT_TEMPLATE.format(
                old_summary=old_summary or "无",
                old_messages=self.format_messages(old_messages),
            )
            new_summary = self._collect_llm_text(prompt)[: self.config.SUMMARY_MAX_WORDS]
            if not new_summary:
                return
            self.mysql_client.cursor.execute("""
                INSERT INTO chat_summary (user_id, session_id, summary, created_at, updated_at)
                VALUES (%s, %s, %s, NOW(), NOW())
                ON DUPLICATE KEY UPDATE
                    user_id = VALUES(user_id),
                    summary = VALUES(summary),
                    updated_at = NOW()
            """, (user_id or "default", session_id, new_summary))
            self.mysql_client.connection.commit()
        except Exception as e:
            logger.error("summary_update_failed user_id=%s session_id=%s error=%s", user_id, session_id, e)
            try:
                self.mysql_client.connection.rollback()
            except Exception:
                pass

    def extract_user_memory(self, user_query: str, assistant_answer: str) -> dict[str, Any]:
        try:
            prompt = USER_MEMORY_EXTRACT_PROMPT_TEMPLATE.format(
                user_query=user_query,
                assistant_answer=assistant_answer,
            )
            raw = self._collect_llm_text(prompt)
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.strip("`")
                raw = raw.replace("json\n", "", 1).replace("JSON\n", "", 1)
            memory = json.loads(raw)
            if not isinstance(memory, dict):
                return {"should_save": False}
            return memory
        except json.JSONDecodeError as e:
            logger.error("memory_extract_failed json_parse_error=%s", e)
            return {"should_save": False}
        except Exception as e:
            logger.error("memory_extract_failed error=%s", e)
            return {"should_save": False}

    def save_user_memory(self, user_id: str, session_id: str, memory: dict[str, Any]):
        if not memory or not memory.get("should_save"):
            return
        content = (memory.get("content") or "").strip()
        memory_type = (memory.get("memory_type") or "fact").strip()
        if not content:
            return
        importance_score = float(memory.get("importance_score") or 0.5)
        importance_score = max(0.0, min(1.0, importance_score))

        try:
            self.mysql_client.cursor.execute(
                "SELECT id, importance_score FROM user_memory WHERE user_id = %s AND content = %s LIMIT 1",
                (user_id or "default", content),
            )
            row = self.mysql_client.cursor.fetchone()
            if row:
                memory_id = row[0]
                self.mysql_client.cursor.execute("""
                    UPDATE user_memory
                    SET importance_score = GREATEST(importance_score, %s), updated_at = NOW()
                    WHERE id = %s
                """, (importance_score, memory_id))
                self.mysql_client.connection.commit()
                return

            self.mysql_client.cursor.execute("""
                INSERT INTO user_memory
                    (user_id, memory_type, content, importance_score, source_session_id, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, NOW(), NOW())
            """, (user_id or "default", memory_type, content, importance_score, session_id))
            memory_id = self.mysql_client.cursor.lastrowid
            self.mysql_client.connection.commit()
        except Exception as e:
            logger.error("memory_save_failed user_id=%s session_id=%s error=%s", user_id, session_id, e)
            try:
                self.mysql_client.connection.rollback()
            except Exception:
                pass
            return

        self._save_memory_vector(memory_id, user_id or "default", memory_type, content, importance_score)

    def search_user_memory(self, user_id: str, query: str, top_k: Optional[int] = None) -> list[dict[str, Any]]:
        top_k = top_k or self.config.USER_MEMORY_TOP_K
        vector_results = self._search_memory_vector(user_id or "default", query, top_k)
        if vector_results:
            return vector_results
        try:
            self.mysql_client.cursor.execute("""
                SELECT id, memory_type, content, importance_score, updated_at
                FROM user_memory
                WHERE user_id = %s
                ORDER BY importance_score DESC, updated_at DESC
                LIMIT %s
            """, (user_id or "default", top_k))
            rows = self.mysql_client.cursor.fetchall()
            return [
                {
                    "id": row[0],
                    "memory_type": row[1],
                    "content": row[2],
                    "importance_score": row[3],
                    "updated_at": row[4],
                }
                for row in rows
            ]
        except Exception as e:
            logger.error("search_user_memory_failed user_id=%s error=%s", user_id, e)
            return []

    def build_memory_context(self, user_id: str, session_id: str, user_query: str) -> str:
        memories = self.search_user_memory(user_id, user_query)
        summary = self.get_session_summary(session_id)
        recent_messages = self.get_recent_messages(session_id)
        return self._clip_memory_context(
            user_query=user_query,
            user_memories=self.format_memories(memories),
            session_summary=summary,
            recent_messages=self.format_messages(recent_messages),
        )

    def build_chat_context(self, user_id: str, session_id: str, user_query: str, retrieved_docs=None) -> str:
        memories = self.search_user_memory(user_id, user_query)
        summary = self.get_session_summary(session_id)
        recent_messages = self.get_recent_messages(session_id)
        return self._clip_memory_context(
            user_query=user_query,
            user_memories=self.format_memories(memories),
            session_summary=summary,
            recent_messages=self.format_messages(recent_messages),
            retrieved_docs=self.format_docs(retrieved_docs or []),
        )

    def _clip_memory_context(
        self,
        user_query: str,
        user_memories: str,
        session_summary: str,
        recent_messages: str,
        retrieved_docs: str = "",
    ) -> str:
        context = CHAT_CONTEXT_TEMPLATE.format(
            user_memories=user_memories or "无",
            session_summary=session_summary or "无",
            recent_messages=recent_messages or "无",
            retrieved_docs=retrieved_docs or "由知识库检索模块单独提供。",
            user_query=user_query,
        )
        if len(context) <= self.config.MAX_PROMPT_CHARS:
            return context

        context = CHAT_CONTEXT_TEMPLATE.format(
            user_memories="",
            session_summary=session_summary or "无",
            recent_messages=recent_messages or "无",
            retrieved_docs=retrieved_docs or "由知识库检索模块单独提供。",
            user_query=user_query,
        )
        if len(context) <= self.config.MAX_PROMPT_CHARS:
            return context

        recent = self.format_messages_from_text(recent_messages, max_lines=20)
        summary = (session_summary or "")[: max(100, self.config.SUMMARY_MAX_WORDS // 2)]
        context = CHAT_CONTEXT_TEMPLATE.format(
            user_memories="",
            session_summary=summary or "无",
            recent_messages=recent or "无",
            retrieved_docs=retrieved_docs or "由知识库检索模块单独提供。",
            user_query=user_query,
        )
        if len(context) <= self.config.MAX_PROMPT_CHARS:
            return context
        return context[-self.config.MAX_PROMPT_CHARS :]

    @staticmethod
    def format_messages(messages: list[dict[str, Any]]) -> str:
        lines = []
        for item in messages:
            role = item.get("role")
            label = "用户" if role == "user" else "助手"
            content = (item.get("content") or "").strip()
            if content:
                lines.append(f"{label}：{content}")
        return "\n".join(lines)

    @staticmethod
    def format_messages_from_text(text: str, max_lines: int) -> str:
        lines = [line for line in (text or "").splitlines() if line.strip()]
        return "\n".join(lines[-max_lines:])

    @staticmethod
    def format_memories(memories: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"{idx}. {(item.get('content') or '').strip()}"
            for idx, item in enumerate(memories, 1)
            if (item.get("content") or "").strip()
        )

    @staticmethod
    def format_docs(docs) -> str:
        blocks = []
        for idx, doc in enumerate(docs or [], 1):
            metadata = getattr(doc, "metadata", {}) or {}
            content = getattr(doc, "page_content", str(doc))
            source = metadata.get("source") or metadata.get("file_name") or "unknown"
            blocks.append(f"[文档{idx}]\n来源：{source}\n内容：{content}")
        return "\n\n".join(blocks)

    def _ensure_memory_vector_collection(self):
        if not self.vector_store:
            return False
        client = self.vector_store.client
        if client.has_collection(self.user_memory_collection):
            client.load_collection(self.user_memory_collection)
            return True

        schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
        schema.add_field(field_name="user_id", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="memory_type", datatype=DataType.VARCHAR, max_length=50)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="importance_score", datatype=DataType.FLOAT)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.vector_store.dense_dim)
        schema.add_field(field_name="updated_at", datatype=DataType.VARCHAR, max_length=50)
        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_index",
            index_type="IVF_FLAT",
            metric_type="IP",
            params={"nlist": 128},
        )
        client.create_collection(
            collection_name=self.user_memory_collection,
            schema=schema,
            index_params=index_params,
        )
        client.load_collection(self.user_memory_collection)
        return True

    def _save_memory_vector(self, memory_id: int, user_id: str, memory_type: str, content: str, importance_score: float):
        try:
            if not self._ensure_memory_vector_collection():
                return
            embeddings = self.vector_store.embedding_function([content])
            vector_id = hashlib.md5(f"{user_id}:{memory_id}".encode("utf-8")).hexdigest()
            self.vector_store.client.upsert(
                collection_name=self.user_memory_collection,
                data=[
                    {
                        "id": vector_id,
                        "user_id": user_id,
                        "memory_type": memory_type,
                        "content": content,
                        "importance_score": importance_score,
                        "dense_vector": self.vector_store._dense_vector_to_float32(embeddings["dense"][0]),
                        "updated_at": str(int(time.time())),
                    }
                ],
            )
        except Exception as e:
            logger.error("memory_vector_save_failed user_id=%s memory_id=%s error=%s", user_id, memory_id, e)

    def _search_memory_vector(self, user_id: str, query: str, top_k: int) -> list[dict[str, Any]]:
        try:
            if not self.vector_store or not self.vector_store.client.has_collection(self.user_memory_collection):
                return []
            embeddings = self.vector_store.embedding_function([query])
            results = self.vector_store.client.search(
                collection_name=self.user_memory_collection,
                data=[self.vector_store._dense_vector_to_float32(embeddings["dense"][0])],
                anns_field="dense_vector",
                limit=top_k,
                filter=f'user_id == "{user_id}"',
                output_fields=["memory_type", "content", "importance_score", "updated_at"],
            )[0]
            memories = []
            for hit in results:
                entity = hit.get("entity", {})
                memories.append(
                    {
                        "memory_type": entity.get("memory_type"),
                        "content": entity.get("content"),
                        "importance_score": entity.get("importance_score", 0.5),
                        "updated_at": entity.get("updated_at"),
                    }
                )
            return memories
        except Exception as e:
            logger.error("search_user_memory_vector_failed user_id=%s error=%s", user_id, e)
            return []
