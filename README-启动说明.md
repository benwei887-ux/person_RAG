# 启动说明

本文档用于在下次重新打开项目时，尽快恢复到当前可运行状态。

## 当前保存点

- 项目目录: `E:\AllCode\integrated_qa_system`
- 当前已保存提交: `110fcf4`
- 提交说明: `chore: save current project state`

如果后续代码被改乱，需要回到当前状态，可执行:

```powershell
git checkout 110fcf4
```

如果只是查看当前提交号，可执行:

```powershell
git log -1 --oneline
```

## 启动入口

当前服务主入口是:

- `app.py`

默认启动方式:

```powershell
cd E:\AllCode\integrated_qa_system
python app.py
```

服务默认监听:

- `http://127.0.0.1:8000`
- 局域网访问: `http://<本机IP>:8000`

浏览器首页:

- `http://127.0.0.1:8000/`

健康检查:

- `http://127.0.0.1:8000/health`

## 运行前提

这个项目不是纯前端页面，`app.py` 在启动时会立即初始化以下依赖:

- MySQL
- Redis
- Milvus
- DashScope / OpenAI 兼容接口

这意味着只要其中任意一个关键依赖不可用，服务就可能在启动阶段直接报错。

## Python 环境

项目当前环境文件显示使用的是 Python 3.10。

可选方式一: 使用现有 Conda 环境

```powershell
conda activate oooo
cd E:\AllCode\integrated_qa_system
python app.py
```

可选方式二: 新建虚拟环境后安装依赖

```powershell
cd E:\AllCode\integrated_qa_system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

如果需要尽量贴近当前环境，可优先参考:

- `requirements-lock.txt`
- `environment.yml`
- `conda-explicit.txt`

## 配置文件

主配置文件:

- `config.ini`

当前配置项包含:

### MySQL

```ini
[mysql]
host = localhost
user = root
password = your_mysql_password_here
database = subjects_kg
```

### Redis

```ini
[redis]
host = localhost
port = 6379
username =
password = your_redis_password_here
db = 0
```

### Milvus

```ini
[milvus]
host = 127.0.0.1
port = 19530
database_name = edu_knowledge
collection_name = edurag_final
```

### LLM / TTS

```ini
[llm]
model = qwen-plus
dashscope_api_key = your_dashscope_api_key_here
dashscope_base_url = https://dashscope.aliyuncs.com/compatible-mode/v1
dashscope_tts_base_url = https://dashscope.aliyuncs.com/api/v1
dashscope_tts_websocket_url = wss://dashscope.aliyuncs.com/api-ws/v1/inference
tts_model = qwen3-tts-flash
tts_format = mp3
tts_sample_rate = 22050
```

### 应用配置

```ini
[app]
valid_sources = ["ai", "java", "test", "ops", "bigdata"]
customer_service_phone = 12345678
```

## 外部服务检查清单

启动前建议先确认下面四项。

### 1. MySQL

要求:

- MySQL 服务已启动
- 数据库 `subjects_kg` 已存在
- 用户名密码与 `config.ini` 一致

注意:

- 代码会自动创建 `chat_sessions` 和 `conversations` 表
- 但不会自动创建数据库 `subjects_kg`
- 如果数据库不存在，启动会失败

建议检查:

```powershell
mysql -h localhost -u root -p
```

进入 MySQL 后可检查:

```sql
SHOW DATABASES;
USE subjects_kg;
SHOW TABLES;
```

### 2. Redis

要求:

- Redis 服务已启动
- 密码与 `config.ini` 一致，当前是 `1234`

说明:

- `mysql_qa/cache/redis_client.py` 启动时会主动 `ping()`
- 认证失败或连接失败会直接报错

### 3. Milvus

要求:

- Milvus 服务已启动
- 端口 `19530` 可连通
- 数据库 `edu_knowledge` 可访问
- 集合名 `edurag_final` 与配置一致

说明:

- `rag_qa/core/vector_store.py` 启动时会连接 Milvus
- 若集合不存在，代码会尝试创建或加载集合
- 但前提是 Milvus 本身可用

### 4. DashScope API Key

要求:

- `config.ini` 中的 `dashscope_api_key` 有效
- 当前机器可以访问阿里云 DashScope 接口

说明:

- 大模型问答和 TTS 都依赖这里的配置
- Key 失效、网络不通或额度问题都会导致运行时报错

## 标准启动流程

推荐下次打开项目时按这个顺序执行。

### 1. 进入项目目录

```powershell
cd E:\AllCode\integrated_qa_system
```

### 2. 激活环境

如果你之前就是用 Conda 环境运行的:

```powershell
conda activate oooo
```

如果不是，按你自己的 Python 3.10 环境激活即可。

### 3. 检查关键服务

至少确认:

- MySQL 已启动
- Redis 已启动
- Milvus 已启动

### 4. 启动应用

```powershell
python app.py
```

也可以用 `uvicorn` 直接启动:

```powershell
uvicorn app:app --host 0.0.0.0 --port 8000
```

### 5. 打开页面验证

浏览器访问:

```text
http://127.0.0.1:8000/
```

接口验证:

```text
http://127.0.0.1:8000/health
```

## 启动成功的典型表现

以下现象说明基本启动成功:

- 控制台出现 Uvicorn 启动日志
- 访问 `/` 返回 200
- 访问 `/health` 返回 `{"status":"healthy"}`
- 访问 `/api/sources` 返回知识源列表

## 当前主要接口

当前服务除了标准接口，还兼容了一部分旧客户端接口。

### 标准接口

- `GET /`
- `POST /api/create_session`
- `GET /api/sessions`
- `DELETE /api/sessions/{session_id}`
- `GET /api/history/{session_id}`
- `DELETE /api/history/{session_id}`
- `POST /api/query`
- `POST /api/tts`
- `GET /api/sources`
- `GET /health`
- `WS /api/stream`

### 兼容接口

- `GET /status`
- `POST /chat`
- `POST /chat-stream`

详细字段说明见:

- `API接口文档.md`

## 常见问题

### 1. 启动时报 MySQL 连接失败

优先检查:

- MySQL 服务是否启动
- `subjects_kg` 数据库是否已创建
- 用户名密码是否正确

### 2. 启动时报 Redis 认证失败

优先检查:

- `config.ini` 里的 Redis 密码是否正确
- Redis 是否开启了密码认证
- 环境变量是否覆盖了 `REDIS_PASSWORD`

### 3. 启动时报 Milvus 连接失败

优先检查:

- Milvus 是否运行在 `127.0.0.1:19530`
- 数据库名 `edu_knowledge` 是否可访问
- 本机网络或防火墙是否阻断端口

### 4. 页面能打开但问答失败

优先检查:

- DashScope API Key 是否有效
- 外网是否可访问 DashScope
- MySQL / Redis / Milvus 是否正常

### 5. 日志里出现其他设备访问 `/chat-stream`、`/faq/questions`、`/apk/check`

说明:

- `192.168.x.x` 这类来源通常是局域网内其他设备
- `/chat-stream` 现在已经有兼容实现
- `/faq/questions` 和 `/apk/check` 仍不是当前项目接口

## 日志位置

当前日志文件配置为:

- `logs/app.log`

如果启动失败，优先查看:

- 控制台报错
- `logs/app.log`

## 恢复建议

如果下次打开无法运行，建议按下面顺序排查。

1. 先确认当前代码还在提交 `110fcf4` 或其后续可用版本
2. 再确认 Python 环境仍是 3.10 且依赖完整
3. 再确认 MySQL、Redis、Milvus 都在运行
4. 最后确认 `config.ini` 中的连接参数和 Key 没被改坏

## 最短恢复路径

如果你只是想最快恢复到当前状态，优先执行:

```powershell
cd E:\AllCode\integrated_qa_system
git checkout 110fcf4
conda activate oooo
python app.py
```

如果这里仍然失败，问题通常已经不在代码，而在环境或外部服务。
