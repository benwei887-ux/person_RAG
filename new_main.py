# -*- coidng:utf-8 -*-
# 导入 MySQL 和 Redis 客户端，管理数据库和缓存
from mysql_qa import MySQLClient, RedisClient, BM25Search
# 导入 RAG 系统组件，用于知识库检索和答案生成
from rag_qa import VectorStore, RAGSystem
# 导入配置和日志工具，用于系统配置和日志记录
from base import logger, Config
# 导入 OpenAI 客户端，用于调用 DashScope API
from openai import OpenAI
# 导入时间库，用于记录处理时间
import time
# 导入 UUID 库，生成唯一会话 ID
import uuid
import threading
# 导入 pymysql 错误处理，用于数据库操作的异常捕获
import pymysql
from memory_service import MemoryService


class IntegratedQASystem:
    def __init__(self):
        # 初始化日志工具，用于记录系统运行信息
        self.logger = logger
        # 初始化配置对象，加载系统参数
        self.config = Config()
        # 初始化 MySQL 客户端，用于数据库操作
        self.mysql_client = MySQLClient()
        # 初始化 Redis 客户端，用于缓存管理
        self.redis_client = RedisClient()
        # 初始化 BM25 搜索模块，结合 MySQL 和 Redis
        self.bm25_search = BM25Search(self.redis_client, self.mysql_client)
        try:
            # 初始化 OpenAI 客户端，连接 DashScope API
            self.client = OpenAI(api_key=self.config.DASHSCOPE_API_KEY,
                                 base_url=self.config.DASHSCOPE_BASE_URL)
        except Exception as e:
            # 记录 OpenAI 初始化失败的错误日志
            self.logger.error(f"OpenAI 客户端初始化失败：{e}")
            # 抛出异常，终止初始化
            raise
        # 初始化向量存储，用于 RAG 系统的知识库管理
        self.vector_store = VectorStore()
        # 初始化 RAG 系统，传入向量存储和 DashScope API 调用函数
        self.rag_system = RAGSystem(self.vector_store, self.call_dashscope)
        self.memory_service = MemoryService(self.mysql_client, self.call_dashscope, self.vector_store)
        # 初始化会话表和对话历史表，用于存储会话窗口及聊天记录
        self.init_session_table()
        self.init_conversation_table()
        self.memory_service.init_tables()
        self.sync_sessions_from_conversations()

    def init_session_table(self):
        """初始化会话元数据表，用于管理会话窗口"""
        try:
            self.mysql_client.cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_sessions(
                    session_id VARCHAR(36) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci PRIMARY KEY,
                    title VARCHAR(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL,
                    created_at DATETIME NOT NULL,
                    updated_at DATETIME NOT NULL
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """)
            self.mysql_client.connection.commit()
            self.logger.info("会话表初始化成功")
        except pymysql.MySQLError as e:
            self.logger.error(f"初始化会话表失败：{e}")
            raise

    def init_conversation_table(self):
        """初始化 MySQL 中的 conversations 表，用于存储对话历史"""
        try:
            # 创建 conversations 表，包含会话 ID、问题、答案和时间戳
            self.mysql_client.cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations(
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    session_id VARCHAR(36) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                    question TEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                    answer TEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
                    timestamp DATETIME NOT NULL,
                    INDEX idx_session_id (session_id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """)
            # 提交数据库事务
            self.mysql_client.connection.commit()
            # 记录表初始化成功的日志
            self.logger.info("对话历史表初始化成功")
        except pymysql.MySQLError as e:
            # 记录表初始化失败的错误日志
            self.logger.error(f"初始化对话历史表失败：{e}")
            # 抛出异常，终止初始化
            raise

    def sync_sessions_from_conversations(self):
        """兼容旧数据：将已有对话记录回填到会话表"""
        try:
            self.mysql_client.cursor.execute("""
                INSERT IGNORE INTO chat_sessions (session_id, title, created_at, updated_at)
                SELECT
                    first_conv.session_id,
                    LEFT(first_conv.question, 60) AS title,
                    first_conv.timestamp AS created_at,
                    latest_conv.updated_at
                FROM conversations first_conv
                INNER JOIN (
                    SELECT session_id, MIN(id) AS first_id
                    FROM conversations
                    GROUP BY session_id
                ) first_ids ON first_ids.first_id = first_conv.id
                INNER JOIN (
                    SELECT session_id, MAX(timestamp) AS updated_at
                    FROM conversations
                    GROUP BY session_id
                ) latest_conv ON latest_conv.session_id = first_conv.session_id
            """)
            self.mysql_client.connection.commit()
        except pymysql.MySQLError as e:
            self.logger.error(f"回填历史会话失败：{e}")
            try:
                self.mysql_client.connection.rollback()
            except Exception:
                pass
            raise

    def _reconnect_if_needed(self):
        """检查并重连 MySQL"""
        try:
            # 检查连接是否有效
            self.mysql_client.connection.ping(reconnect=True)
        except Exception as e:
            # 记录重连失败的错误日志
            self.logger.error(f"MySQL 重连失败：{e}")
            # 重新创建连接
            self.mysql_client = MySQLClient()
            self.bm25_search.mysql_client = self.mysql_client
            if hasattr(self, "memory_service"):
                self.memory_service.mysql_client = self.mysql_client

    def call_dashscope(self, prompt):
            """调用 DashScope API 生成答案（流式输出）"""
            llm_start = time.time()
            first_token_logged = False
            token_count = 0
            try:
                # 创建聊天完成请求，启用流式输出
                completion = self.client.chat.completions.create(
                    model=self.config.LLM_MODEL,  # 使用配置中的语言模型
                    messages=[
                        {"role": "system", "content": "你是一个有用的助手。回答简洁、准确，不输出思考过程，不使用 <think> 标签。"},  # 系统提示
                        {"role": "user", "content": prompt},  # 用户输入的提示
                    ],
                    timeout=120,  # 设置 120 秒超时
                    stream=True,  # 启用流式输出
                    extra_body={"enable_thinking": False},
                )
                # 遍历流式输出的每个 chunk
                for chunk in completion:
                    if chunk.choices and chunk.choices[0].delta.content:
                        content = chunk.choices[0].delta.content
                        token_count += 1
                        if not first_token_logged:
                            self.logger.info(
                                "dashscope first token in %.2fs (model=%s, prompt_len=%d)",
                                time.time() - llm_start,
                                self.config.LLM_MODEL,
                                len(prompt),
                            )
                            first_token_logged = True
                        yield content
                self.logger.info(
                    "dashscope stream finished in %.2fs (model=%s, tokens=%d, prompt_len=%d)",
                    time.time() - llm_start,
                    self.config.LLM_MODEL,
                    token_count,
                    len(prompt),
                )
            except Exception as e:
                # 记录 API 调用失败的错误日志
                self.logger.error(f"LLM 调用失败：{e}")
                self.logger.error(
                    "dashscope stream failed after %.2fs (model=%s, prompt_len=%d)",
                    time.time() - llm_start,
                    self.config.LLM_MODEL,
                    len(prompt),
                )
                # 使用 yield 返回错误信息
                yield f"错误：LLM 调用失败 - {type(e).__name__}: {str(e)}"


    def _fetch_recent_history(self, session_id):
        """获取最近 5 轮对话历史"""
        return self._fetch_history(session_id, limit=5)

    def _fetch_history(self, session_id, limit=None):
        """获取指定会话的完整历史，可选限制最近若干轮"""
        try:
            # 检查并重连
            self._reconnect_if_needed()

            sql = """
                SELECT question, answer
                FROM conversations
                WHERE session_id = %s
                ORDER BY timestamp DESC, id DESC
            """
            params = [session_id]
            if limit is not None:
                sql += "\nLIMIT %s"
                params.append(limit)

            self.mysql_client.cursor.execute(sql, tuple(params))
            # 将查询结果转换为字典列表
            history = [{"question": row[0], "answer": row[1]} for row in self.mysql_client.cursor.fetchall()]
            # 反转结果，按时间正序返回
            return history[::-1]

        except pymysql.MySQLError as e:
            # 记录查询失败的错误日志
            self.logger.error(f"获取对话历史失败：{e}")
            # 返回空列表
            return []

    def get_session_history(self, session_id ):
        """从 MySQL 获取会话历史"""
        return self._fetch_history(session_id)

    def get_context_history(self, session_id, limit=5):
        """获取用于模型上下文的最近若干轮会话"""
        return self._fetch_history(session_id, limit=limit)

    def create_session(self, session_id=None):
        """创建会话窗口，若已存在则直接返回"""
        session_id = session_id or str(uuid.uuid4())
        try:
            self._reconnect_if_needed()
            self.mysql_client.cursor.execute("""
                INSERT INTO chat_sessions (session_id, created_at, updated_at)
                VALUES (%s, NOW(), NOW())
                ON DUPLICATE KEY UPDATE updated_at = updated_at
            """, (session_id,))
            self.mysql_client.connection.commit()
            return {"session_id": session_id}
        except pymysql.MySQLError as e:
            self.logger.error(f"创建会话失败：{e}")
            try:
                self.mysql_client.connection.rollback()
            except Exception:
                pass
            raise

    def list_sessions(self, limit=50):
        """获取会话窗口列表，包含最新一条记录摘要"""
        try:
            self._reconnect_if_needed()
            self.mysql_client.cursor.execute("""
                SELECT
                    s.session_id,
                    COALESCE(s.title, '') AS title,
                    s.created_at,
                    s.updated_at,
                    COALESCE(stats.message_count, 0) AS message_count,
                    COALESCE(last_conv.question, '') AS last_question,
                    COALESCE(last_conv.answer, '') AS last_answer
                FROM chat_sessions s
                LEFT JOIN (
                    SELECT session_id, COUNT(*) AS message_count, MAX(id) AS last_id
                    FROM conversations
                    GROUP BY session_id
                ) stats ON stats.session_id = s.session_id
                LEFT JOIN conversations last_conv ON last_conv.id = stats.last_id
                ORDER BY s.updated_at DESC, s.created_at DESC
                LIMIT %s
            """, (limit,))
            rows = self.mysql_client.cursor.fetchall()
            return [
                {
                    "session_id": row[0],
                    "title": row[1] or "新会话",
                    "created_at": row[2].isoformat() if row[2] else None,
                    "updated_at": row[3].isoformat() if row[3] else None,
                    "message_count": row[4],
                    "last_question": row[5],
                    "last_answer": row[6],
                }
                for row in rows
            ]
        except pymysql.MySQLError as e:
            self.logger.error(f"获取会话列表失败：{e}")
            return []

    def update_session_history(
        self,
        session_id: str,
        question: str,
        answer: str,
        user_id: str = "default",
        save_messages: bool = True,
    ) -> list:
        """更新会话历史到 MySQL，保留完整聊天记录"""
        try:
            # 检查并重连
            self._reconnect_if_needed()
            self.create_session(session_id)
            # 插入新的对话记录
            self.mysql_client.cursor.execute("""
                INSERT INTO conversations (session_id, question, answer, timestamp)
                VALUES (%s, %s, %s, NOW())
            """, (session_id, question, answer))
            self.mysql_client.cursor.execute("""
                UPDATE chat_sessions
                SET
                    title = CASE
                        WHEN title IS NULL OR title = '' THEN LEFT(%s, 60)
                        ELSE title
                    END,
                    updated_at = NOW()
                WHERE session_id = %s
            """, (question.strip(), session_id))
            # 获取更新后的对话历史
            history = self._fetch_history(session_id)
            # 提交事务
            self.mysql_client.connection.commit()
            # 记录更新成功的日志
            self.logger.info(f"会话 {session_id} 历史更新成功")
            # 返回更新后的历史
            if save_messages and hasattr(self, "memory_service"):
                self.memory_service.save_message(user_id, session_id, "user", question)
                self.memory_service.save_message(user_id, session_id, "assistant", answer)
            return history
        except pymysql.MySQLError as e:
            # 记录数据库操作失败的错误日志
            self.logger.error(f"更新会话历史失败：{e}")
            # 回滚事务
            try:
                self.mysql_client.connection.rollback()
            except Exception:
                pass
            # 抛出异常
            raise
        except Exception as e:
            # 记录意外错误的日志
            self.logger.error(f"更新会话历史意外错误：{e}")
            # 回滚事务
            try:
                self.mysql_client.connection.rollback()
            except Exception:
                pass
            # 抛出异常
            raise

    @staticmethod
    def _should_store_answer(answer: str) -> bool:
        normalized = (answer or "").strip()
        if not normalized:
            return False

        blocked_prefixes = (
            "错误：LLM 调用失败",
            "抱歉，处理专业咨询问题时发生错误",
            "抱歉，处理问题时出错",
        )
        return not normalized.startswith(blocked_prefixes)

    def clear_session_history(self, session_id: str) -> bool:
        """清除指定会话历史"""
        try:
            self._reconnect_if_needed()
            # 删除指定 session_id 的所有对话记录
            self.mysql_client.cursor.execute("""
                DELETE FROM conversations
                WHERE session_id = %s
            """, (session_id,))
            self.mysql_client.cursor.execute("""
                UPDATE chat_sessions
                SET title = NULL, updated_at = NOW()
                WHERE session_id = %s
            """, (session_id,))
            # 提交事务
            self.mysql_client.connection.commit()
            # 记录清除成功的日志
            self.logger.info(f"会话 {session_id} 历史已清除")
            # 返回 True 表示成功
            return True
        except pymysql.MySQLError as e:
            # 记录清除失败的错误日志
            self.logger.error(f"清除会话历史失败：{e}")
            # 回滚事务
            try:
                self.mysql_client.connection.rollback()
            except Exception:
                pass     # 抛出异常
            # 返回 False 表示失败
            return False

    def delete_session(self, session_id: str) -> bool:
        """删除指定会话窗口及其全部聊天记录"""
        try:
            self._reconnect_if_needed()
            self.mysql_client.cursor.execute("""
                DELETE FROM conversations
                WHERE session_id = %s
            """, (session_id,))
            self.mysql_client.cursor.execute("""
                DELETE FROM chat_sessions
                WHERE session_id = %s
            """, (session_id,))
            self.mysql_client.connection.commit()
            self.logger.info(f"会话 {session_id} 已删除")
            return True
        except pymysql.MySQLError as e:
            self.logger.error(f"删除会话失败：{e}")
            try:
                self.mysql_client.connection.rollback()
            except Exception:
                pass
            return False

    def query(
        self,
        query,
        source_filter=None,
        session_id=None,
        user_id="default",
        enable_query_rewrite=False,
        enable_rerank=True,
    ):
        # print(f'你好')
        """查询集成系统，支持对话历史和流式输出"""
        start_time = time.time()  # 记录查询开始时间
        # 记录查询信息到日志
        self.logger.info(f"处理查询：'{query}' (会话 ID: {session_id})")
        # 获取对话历史，若无 session_id 则返回空列表
        if session_id:
            self.create_session(session_id)
            self.memory_service.save_message(user_id, session_id, "user", query)
            history = self.memory_service.build_memory_context(user_id, session_id, query)
        else:
            history = ""
        # print(f'history--->{history}')
        # 执行 BM25 搜索，获取答案和是否需要 RAG 的标志
        if source_filter:
            answer, need_rag = "", True
        else:
            answer, need_rag = self.bm25_search.search(query, threshold=0.85)
        # print(f'answer-——》{answer}')
        # print(f'need_rag-——》{need_rag}')
        if answer:
            # 如果找到可靠答案，记录答案到日志
            self.logger.info(f"MySQL 答案：{answer}")
            if session_id and self._should_store_answer(answer):
                # 更新对话历史
                self.memory_service.save_message(user_id, session_id, "assistant", answer)
                self.update_session_history(session_id, query, answer, user_id=user_id, save_messages=False)
                self._start_memory_post_tasks(user_id, session_id, query, answer)
            # 计算处理时间
            processing_time = time.time() - start_time
            # 记录处理时间到日志
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            # 一次性返回答案，标记为完整
            yield answer, True
        elif need_rag:
            self.logger.info("无可靠 MySQL 答案，回退到 RAG")
            # 初始化收集完整答案的字符串
            collected_answer = ""
            error_occurred = False
            try:
                # 从 RAG 系统获取流式输出
                for token in self.rag_system.generate_answer(
                    query,
                    source_filter=source_filter,
                    history=history,
                    enable_query_rewrite=enable_query_rewrite,
                    enable_rerank=enable_rerank,
                ):
                    # 累积答案
                    collected_answer += token
                    # 逐 token 返回，标记为部分答案
                    yield token, False
            except Exception as e:
                self.logger.error(f"RAG 系统调用失败：{e}", exc_info=True)
                error_msg = f"抱歉，处理专业咨询问题时发生错误：{str(e)}"
                yield error_msg, False
                collected_answer = error_msg
                error_occurred = True

            if (
                session_id
                and collected_answer
                and not error_occurred
                and self._should_store_answer(collected_answer)
            ):
                self.memory_service.save_message(user_id, session_id, "assistant", collected_answer)
                self.update_session_history(
                    session_id,
                    query,
                    collected_answer,
                    user_id=user_id,
                    save_messages=False,
                )
                self._start_memory_post_tasks(user_id, session_id, query, collected_answer)
                # 更新对话历史，存储完整答案
            # 计算处理时间
            processing_time = time.time() - start_time
            # 记录处理时间到日志
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            # 返回空字符串，标记流结束
            yield "", True

        else:
            # 如果无答案，记录信息到日志
            self.logger.info("未找到答案")
            # 计算处理时间
            processing_time = time.time() - start_time
            # 记录处理时间到日志
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            # 一次性返回默认答案，标记为完整
            yield "未找到答案", True

    def _start_memory_post_tasks(self, user_id: str, session_id: str, query: str, answer: str):
        try:
            thread = threading.Thread(
                target=self._run_memory_post_tasks,
                args=(user_id, session_id, query, answer),
                daemon=True,
                name=f"memory-post-{session_id}",
            )
            thread.start()
        except Exception as e:
            self.logger.error("memory_post_thread_start_failed user_id=%s session_id=%s error=%s", user_id, session_id, e)

    def _run_memory_post_tasks(self, user_id: str, session_id: str, query: str, answer: str):
        try:
            if self.memory_service.should_update_summary(session_id):
                self.memory_service.update_session_summary(user_id, session_id)
        except Exception as e:
            self.logger.error("summary_update_failed user_id=%s session_id=%s error=%s", user_id, session_id, e)

        try:
            memory = self.memory_service.extract_user_memory(query, answer)
            self.memory_service.save_user_memory(user_id, session_id, memory)
        except Exception as e:
            self.logger.error("memory_save_failed user_id=%s session_id=%s error=%s", user_id, session_id, e)

    def run_rag_evaluation_case(
        self,
        question,
        source_filter=None,
        history=None,
        enable_query_rewrite=True,
        enable_rerank=True,
    ):
        return self.rag_system.run_evaluation_case(
            question,
            source_filter=source_filter,
            history=history,
            enable_query_rewrite=enable_query_rewrite,
            enable_rerank=enable_rerank,
        )


def main():
    # 定义主函数，提供命令行交互界面
    qa_system = IntegratedQASystem()  # 初始化问答系统
    # 生成唯一会话 ID
    session_id = str(uuid.uuid4())
    # 打印欢迎信息
    print("\n欢迎使用集成问答系统！")
    # 打印会话 ID
    print(f"会话 ID: {session_id}")
    # 打印支持的学科类别
    print(f"支持的学科类别：{qa_system.config.VALID_SOURCES}")
    # 提示用户输入查询或退出
    print("输入查询进行问答，输入 'exit' 退出。")
    try:
        while True:
            # 获取用户输入的查询
            query = input("\n输入查询：").strip()
            if query.lower() == "exit":
                # 如果用户输入 exit，记录退出日志
                logger.info("退出系统")
                # 打印退出信息
                print("再见！")
                # 退出循环
                break
            # 获取用户输入的学科过滤
            source_filter = input(f"请输入学科类别 ({'/'.join(qa_system.config.VALID_SOURCES)}) (直接回车默认不过滤): ").strip()
            if source_filter and source_filter not in qa_system.config.VALID_SOURCES:
                # 如果学科过滤无效，记录警告日志
                logger.warning(f"无效的学科类别 '{source_filter}'，将不过滤")
                # 设置为空，忽略过滤
                source_filter = None
            # 打印答案提示
            print("\n答案：", end="", flush=True)
            # 初始化累积答案的字符串
            answer = ""
            # 迭代 query 方法的生成器
            for token, is_complete in qa_system.query(query, source_filter=source_filter, session_id=session_id):
                if token:
                    # 仅当 token 非空时打印
                    print(token, end="", flush=True)
                    # 累积答案
                    answer += token
                if is_complete:
                    # 如果是完整答案或流结束，换行并退出循环
                    print()
                    break
            # 打印对话历史
            history = qa_system.get_session_history(session_id)
            print("\n最近对话历史:")
            for idx, entry in enumerate(history, 1):
                # 按顺序打印历史记录
                print(f"{idx}. 问：{entry['question']}\n   答：{entry['answer']}")
    except Exception as e:
        # 记录系统错误日志
        logger.error(f"系统错误：{e}")
        # 打印错误信息
        print(f"发生错误：{e}")
    finally:
        # 关闭 MySQL 连接
        qa_system.mysql_client.close()


if __name__ == "__main__":
    # new_qa_system = IntegratedQASystem()
    # answer = new_qa_system.query(query='什么是 AI')
    # for value in answer:
    #     print(value)
    # # results = new_qa_system._fetch_recent_history(session_id="603db0cf-cfa0-4433-9078-f37f3b29fd7c")
    # # print(results)
    main()
