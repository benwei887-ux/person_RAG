# 集成问答系统 API 接口文档

本文档按 `E:\AllCode\integrated_qa_system\app.py` 当前实际路由整理（含兼容接口）。

## 基本信息

- Base URL: `http://<host>:8000`
- 请求/响应编码: `UTF-8`
- JSON 接口: `application/json`
- 流式接口:
  - WebSocket: `/api/stream`
  - SSE: `/chat-stream`
- CORS: `*`

## 接口总览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 返回前端首页 `static/index.html` |
| GET | `/health` | 健康检查 |
| GET | `/status` | 兼容状态检查 |
| POST | `/api/create_session` | 创建会话 |
| GET | `/api/sessions` | 获取会话列表 |
| DELETE | `/api/sessions/{session_id}` | 删除会话 |
| GET | `/api/history/{session_id}` | 获取会话历史 |
| DELETE | `/api/history/{session_id}` | 清空会话历史 |
| GET | `/api/roles` | 获取角色列表 |
| POST | `/api/roles` | 创建角色 |
| DELETE | `/api/roles/{role_key}` | 删除角色及其向量数据 |
| GET | `/api/roles/{role_key}/documents` | 获取角色文档列表 |
| POST | `/api/roles/{role_key}/upload` | 上传角色知识库文件 |
| GET | `/api/sources` | 获取知识源/角色配置汇总 |
| POST | `/api/query` | 标准问答入口（必要时引导到流式） |
| WS | `/api/stream` | WebSocket 流式问答 |
| POST | `/api/tts` | 文本转语音 |
| POST | `/chat` | 兼容非流式聊天接口 |
| POST | `/chat-stream` | 兼容 SSE 流式聊天接口 |

## 1. 通用接口

### 1.1 首页

```http
GET /
```

返回 `static/index.html`。

### 1.2 健康检查

```http
GET /health
```

返回示例:

```json
{
  "status": "healthy"
}
```

### 1.3 兼容状态检查

```http
GET /status
```

返回示例:

```json
{
  "status": "ok",
  "service": "integrated_qa_system"
}
```

## 2. 会话与历史

### 2.1 创建会话

```http
POST /api/create_session
```

请求体: 无

返回示例:

```json
{
  "session_id": "4ce104dc-81ce-44c7-a901-0b851d775a3e"
}
```

### 2.2 获取会话列表

```http
GET /api/sessions
```

返回示例:

```json
{
  "sessions": [
    {
      "session_id": "4ce104dc-81ce-44c7-a901-0b851d775a3e"
    }
  ]
}
```

说明: `sessions` 内部结构由 `qa_system.list_sessions()` 决定。

### 2.3 删除会话

```http
DELETE /api/sessions/{session_id}
```

路径参数:

| 参数 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `session_id` | string | 是 | 会话 ID |

成功返回:

```json
{
  "status": "success",
  "message": "会话已删除"
}
```

### 2.4 获取会话历史

```http
GET /api/history/{session_id}
```

路径参数:

| 参数 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `session_id` | string | 是 | 会话 ID |

返回示例:

```json
{
  "session_id": "4ce104dc-81ce-44c7-a901-0b851d775a3e",
  "history": [
    {
      "question": "牛顿第一定律是什么？",
      "answer": "牛顿第一定律也叫惯性定律。"
    }
  ]
}
```

### 2.5 清空会话历史

```http
DELETE /api/history/{session_id}
```

成功返回:

```json
{
  "status": "success",
  "message": "历史记录已清除"
}
```

## 3. 角色与知识库

### 3.1 获取角色列表

```http
GET /api/roles
```

返回示例:

```json
{
  "roles": [
    {
      "key": "physics",
      "name": "物理",
      "voice_id": "xxx",
      "knowledge_base_dir": "..."
    }
  ]
}
```

### 3.2 创建角色

```http
POST /api/roles
Content-Type: application/json
```

请求体:

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `name` | string | 是 | 角色名称 |
| `voice_id` | string \| null | 否 | 默认音色 ID |

请求示例:

```json
{
  "name": "物理",
  "voice_id": "xxx"
}
```

返回示例:

```json
{
  "role": {
    "key": "physics",
    "name": "物理",
    "voice_id": "xxx",
    "knowledge_base_dir": "..."
  }
}
```

### 3.3 删除角色

```http
DELETE /api/roles/{role_key}
```

路径参数:

| 参数 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `role_key` | string | 是 | 角色唯一键 |

成功返回:

```json
{
  "status": "success",
  "role": {
    "key": "physics",
    "name": "物理"
  },
  "deleted_chunks": 12
}
```

说明: 接口会先删除该角色对应向量数据，再删除角色配置。

### 3.4 获取角色文档列表

```http
GET /api/roles/{role_key}/documents
```

返回示例:

```json
{
  "role": {
    "key": "physics",
    "name": "物理"
  },
  "files": [
    {
      "name": "chapter1.pdf",
      "path": "..."
    }
  ]
}
```

### 3.5 上传角色知识库文件

```http
POST /api/roles/{role_key}/upload
Content-Type: multipart/form-data
```

表单字段:

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `files` | file[] | 是 | 支持多文件上传 |

支持扩展名:

- `.txt`
- `.md`
- `.pdf`
- `.docx`
- `.pptx`
- `.png`
- `.jpg`
- `.jpeg`

返回示例:

```json
{
  "role": {
    "key": "physics",
    "name": "物理"
  },
  "uploaded_files": [
    {
      "name": "chapter1.pdf",
      "path": "E:\\...\\chapter1.pdf"
    }
  ],
  "chunk_count": 86
}
```

说明:

- 同名文件会自动重命名（附加时间戳）。
- 上传后会立即进行切分并写入向量库。

### 3.6 获取知识源与角色汇总

```http
GET /api/sources
```

返回示例:

```json
{
  "sources": ["physics", "math"],
  "profiles": [
    {
      "display_name": "物理",
      "teacher_role": "物理老师",
      "voice_id": "xxx"
    }
  ],
  "roles": [
    {
      "key": "physics",
      "name": "物理",
      "voice_id": "xxx"
    }
  ]
}
```

## 4. 问答接口

### 4.1 标准问答

```http
POST /api/query
Content-Type: application/json
```

请求体:

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `query` | string | 是 | 用户问题 |
| `source_filter` | string \| null | 否 | 角色/知识源过滤 |
| `session_id` | string \| null | 否 | 会话 ID，不传则自动生成 |

返回字段:

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `answer` | string | 回答内容或提示语 |
| `is_streaming` | boolean | 是否需要走流式接口 |
| `role_profile` | object | 当前角色画像 |
| `session_id` | string | 会话 ID |
| `processing_time` | number | 处理耗时（秒） |

返回示例（直接返回答案）:

```json
{
  "answer": "牛顿第一定律也叫惯性定律。",
  "is_streaming": false,
  "role_profile": {
    "display_name": "物理",
    "teacher_role": "物理老师",
    "voice_id": "xxx"
  },
  "session_id": "4ce104dc-81ce-44c7-a901-0b851d775a3e",
  "processing_time": 0.42
}
```

返回示例（需流式）:

```json
{
  "answer": "请使用 WebSocket 接口获取流式响应",
  "is_streaming": true,
  "role_profile": {
    "display_name": "物理",
    "teacher_role": "物理老师",
    "voice_id": "xxx"
  },
  "session_id": "4ce104dc-81ce-44c7-a901-0b851d775a3e",
  "processing_time": 0.18
}
```

逻辑说明:

- 命中问候语时直接返回非流式结果。
- 当 `source_filter` 有值时，接口会提示改用流式。
- 未指定 `source_filter` 时，会先做 BM25 检索；若需 RAG 则提示改用流式。

### 4.2 WebSocket 流式问答

连接地址:

```text
ws://<host>:8000/api/stream
```

客户端发送:

```json
{
  "query": "请详细解释牛顿第一定律",
  "source_filter": "physics",
  "session_id": "4ce104dc-81ce-44c7-a901-0b851d775a3e"
}
```

服务端消息类型:

`start`:

```json
{
  "type": "start",
  "session_id": "4ce104dc-81ce-44c7-a901-0b851d775a3e",
  "role_profile": {
    "display_name": "物理",
    "teacher_role": "物理老师",
    "voice_id": "xxx"
  }
}
```

`token`:

```json
{
  "type": "token",
  "token": "牛顿第一定律",
  "session_id": "4ce104dc-81ce-44c7-a901-0b851d775a3e"
}
```

`end`:

```json
{
  "type": "end",
  "session_id": "4ce104dc-81ce-44c7-a901-0b851d775a3e",
  "is_complete": true,
  "processing_time": 1.36
}
```

`error`:

```json
{
  "type": "error",
  "error": "具体错误信息"
}
```

## 5. 兼容接口（`/chat` 系列）

### 5.1 兼容非流式聊天

```http
POST /chat
Content-Type: application/json
```

请求体兼容字段:

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `chatInput` | string \| null | 否 | 问题文本（优先级 1） |
| `query` | string \| null | 否 | 问题文本（优先级 2） |
| `text` | string \| null | 否 | 问题文本（优先级 3） |
| `message` | string \| null | 否 | 问题文本（优先级 4） |
| `session_id` | string \| null | 否 | 会话 ID（优先） |
| `sessionId` | string \| null | 否 | 会话 ID（兼容） |
| `source_filter` | string \| null | 否 | 角色/知识源过滤 |

说明:

- 问题文本从 `chatInput/query/text/message` 中按顺序取第一个非空值。
- 会话 ID 从 `session_id/sessionId` 中取值，不传则自动生成。

返回示例:

```json
{
  "success": true,
  "type": "chat",
  "output": "牛顿第一定律也叫惯性定律。",
  "source": "knowledge",
  "session_id": "4ce104dc-81ce-44c7-a901-0b851d775a3e"
}
```

`source` 可能值:

- `knowledge`: 问候语或 BM25 直接命中
- `ai`: 进入 RAG/LLM 后生成

### 5.2 兼容 SSE 流式聊天

```http
POST /chat-stream
Content-Type: application/json
```

请求体字段与 `/chat` 相同，响应为 `text/event-stream`。

SSE 数据格式:

```text
data: {"content":"...","source":"knowledge|ai"}

data: {"done":true,"source":"knowledge|ai","type":"chat"}
```

错误事件:

```text
data: {"error":"具体错误","done":true}
```

## 6. 文本转语音

```http
POST /api/tts
Content-Type: application/json
```

请求体:

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `text` | string | 是 | 待合成文本，不能为空 |
| `voice_id` | string \| null | 否 | 音色 ID，不传走角色默认 |
| `source_filter` | string \| null | 否 | 角色/知识源过滤 |

成功返回示例:

```json
{
  "audio_url": "https://example.com/audio/123.mp3",
  "format": "mp3",
  "voice_id": "xxx",
  "role_profile": {
    "display_name": "物理",
    "teacher_role": "物理老师",
    "voice_id": "xxx"
  }
}
```

失败返回示例:

```json
{
  "detail": {
    "message": "TTS 调用失败",
    "voice_id": "xxx",
    "role_profile": {
      "display_name": "物理",
      "teacher_role": "物理老师",
      "voice_id": "xxx"
    }
  }
}
```

说明: 成功返回结构以 `tts_service.synthesize(...)` 为准，但会额外包含 `role_profile`。

## 7. 状态码说明

| 状态码 | 含义 |
| --- | --- |
| `200` | 成功 |
| `400` | 参数错误（如缺少问题文本、文件类型不支持等） |
| `404` | 资源不存在（如角色不存在） |
| `500` | 服务内部错误 |

## 8. 推荐对接流程

1. 调用 `POST /api/create_session` 初始化会话。
2. 调用 `GET /api/sources` 或 `GET /api/roles` 加载角色数据。
3. 用户提问优先调用 `POST /api/query`。
4. 若 `is_streaming=true`，切换到 `WS /api/stream`（或兼容场景用 `/chat-stream`）。
5. 用 `GET /api/history/{session_id}` 拉取历史消息。
6. 需要语音播放时调用 `POST /api/tts`。

