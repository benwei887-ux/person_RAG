# cache/redis_client.py
import json
import os
import sys

import redis


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(MODULE_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from base import Config, logger


class RedisClient:
    def __init__(self):
        self.logger = logger
        self.config = Config()

        client_kwargs = {
            "host": self.config.REDIS_HOST,
            "port": self.config.REDIS_PORT,
            "db": self.config.REDIS_DB,
            "decode_responses": True,
        }

        if self.config.REDIS_USERNAME:
            client_kwargs["username"] = self.config.REDIS_USERNAME
        if self.config.REDIS_PASSWORD:
            client_kwargs["password"] = self.config.REDIS_PASSWORD

        try:
            self.client = redis.StrictRedis(**client_kwargs)
            # Ping on startup so auth issues fail fast instead of surfacing on first query.
            self.client.ping()
            self.logger.info("Redis 连接成功")
        except redis.AuthenticationError as exc:
            self.logger.error(
                "Redis 认证失败，请检查 [redis] password/username 或环境变量 REDIS_PASSWORD/REDIS_USERNAME: %s",
                exc,
            )
            raise
        except redis.RedisError as exc:
            self.logger.error("Redis 连接失败: %s", exc)
            raise

    def set_data(self, key, value):
        try:
            self.client.set(key, json.dumps(value, ensure_ascii=False))
            self.logger.info("存储数据到 Redis: %s", key)
        except redis.RedisError as exc:
            self.logger.error("Redis 存储失败: %s", exc)

    def get_data(self, key):
        try:
            data = self.client.get(key)
            return json.loads(data) if data else None
        except redis.RedisError as exc:
            self.logger.error("Redis 获取失败: %s", exc)
            return None

    def get_answer(self, query):
        try:
            answer = self.client.get(f"answer:{query}")
            if answer:
                self.logger.info("从 Redis 获取答案: %s", query)
                return answer
            return None
        except redis.RedisError as exc:
            self.logger.error("Redis 查询失败: %s", exc)
            return None


if __name__ == "__main__":
    redcli = RedisClient()
    print(redcli.get_data(key="user2"))
    print(redcli.get_answer(query="黑马程序员"))
