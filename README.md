# AI Scientist

一个可扩展的 AI Scientist 框架，包含：

- 多种 LLM 部署方式：本地 `transformers` 模型、Poe API、OpenAI-compatible API
- 基础 RAG：文本切块、embedding、向量检索、问答接口
- 基础 KG：三元组抽取、图谱持久化、实体查询
- 用户画像记忆：会话历史、个人知识图谱、个性化上下文注入
- 智能体框架：`chat`、`rag`、`kg`、`scientist`、`workflow`
- 前端管理面板：聊天主界面、流式输出、RAG、KG、多智能体工作流

## 架构

```text
src/ai_scientist
├── agents/         # 智能体实现
├── api/            # FastAPI 接口与前端静态页面
├── kg/             # 通用知识图谱
├── memory/         # 用户画像与会话历史
├── providers/      # Poe / OpenAI-like / Local / Embedding provider
├── rag/            # 文档切块、向量存储、检索问答
├── workflows/      # 多智能体协作流程
├── config.py       # YAML 配置加载
├── runtime.py      # 运行时容器与依赖装配
└── cli.py          # 启动入口
```

设计原则：

- provider 可插拔：新增模型后端只需要实现 `BaseLLMProvider` 或 `BaseEmbeddingProvider`
- agent 可扩展：新增 agent 后注册到 `Runtime.build_agents()`
- 用户记忆可复用：历史对话与个人画像沉淀到本地 JSON 图谱
- 接口裸露：所有能力都通过 HTTP 暴露，方便前端、脚本或工作流系统接入

## 环境准备

建议使用项目内虚拟环境：

```bash
cd /home/yang/Downloads/AI-Scientist
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## 配置

复制模板并填写 key：

```bash
cp .env.example .env
```

```env
POE_API_KEY=你的_poe_key
OPENAI_API_KEY=你的_openai_key
AI_SCIENTIST_CONFIG=config/default.yaml
```

默认配置见 [default.yaml](/home/yang/Downloads/AI-Scientist/config/default.yaml)。

当前默认 provider：

- `local_qwen`: `/home/yang/Downloads/pretrained/Qwen3-1.7B`
- `local_embedding`: `/home/yang/Downloads/pretrained/paraphrase-multilingual-MiniLM-L12-v2`
- `poe_small`: Poe OpenAI-compatible 接口，默认使用 `GPT-4.1-nano`

## 启动

```bash
cd /home/yang/Downloads/AI-Scientist
./start.sh
```

启动后：

- `http://127.0.0.1:8000/` 是前端管理面板
- `http://127.0.0.1:8000/docs` 是 Swagger API 文档

## 前端能力

- 主聊天界面：支持会话历史、参数面板、流式输出
- 用户画像 KG：根据用户消息提取偏好、目标、身份等稳定信息
- 多智能体工作流：`planner -> researcher -> critic -> executor`
- RAG 与 KG 面板：可直接索引、查询、抽取和调试

## 主要接口

- `GET /health`
- `GET /providers`
- `GET /agents`
- `POST /chat`
- `POST /chat/stream`
- `POST /rag/index`
- `POST /rag/query`
- `POST /kg/triples`
- `POST /kg/extract`
- `GET /kg/query?entity=...`
- `POST /workflow/run`
- `GET /users/{user_id}/profile`
- `GET /users/{user_id}/history`
- `POST /agents/{agent_name}/run`

## 示例

直接聊天：

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "poe_small",
    "user_id": "demo-user",
    "session_id": "demo-session",
    "messages": [
      {"role": "system", "content": "Reply briefly."},
      {"role": "user", "content": "我喜欢结构化方案，我的目标是做一个智能体平台。请给我一句建议。"}
    ]
  }'
```

运行多智能体工作流：

```bash
curl -X POST http://127.0.0.1:8000/workflow/run \
  -H "Content-Type: application/json" \
  -d '{
    "task": "为 AI Scientist 设计下一阶段的扩展路线。",
    "provider": "poe_small",
    "embedding_provider": "local_embedding",
    "user_id": "demo-user",
    "session_id": "demo-session",
    "include_profile": true,
    "use_rag": true,
    "entity": "AI Scientist"
  }'
```

查看用户画像：

```bash
curl "http://127.0.0.1:8000/users/demo-user/profile?session_id=demo-session"
```

## 如何扩展

新增一个 LLM provider：

1. 在 [base.py](/home/yang/Downloads/AI-Scientist/src/ai_scientist/providers/base.py) 实现 `BaseLLMProvider`
2. 在 [factory.py](/home/yang/Downloads/AI-Scientist/src/ai_scientist/providers/factory.py) 注册
3. 在 [default.yaml](/home/yang/Downloads/AI-Scientist/config/default.yaml) 增加 provider 配置

新增一个 agent：

1. 在 [agents/](/home/yang/Downloads/AI-Scientist/src/ai_scientist/agents) 新建 agent 类
2. 在 [runtime.py](/home/yang/Downloads/AI-Scientist/src/ai_scientist/runtime.py) 注册
3. 自动通过 `/agents` 与 `/agents/{name}/run` 暴露

## 测试

```bash
cd /home/yang/Downloads/AI-Scientist
.venv/bin/python -m pytest tests
```

当前测试覆盖：

- 向量存储读写
- KG 存储读写
- 用户画像记忆
- 多智能体 workflow
- 前端静态资源挂载

## 注意事项

- 我没有把 Poe key 写入仓库；运行时通过环境变量读取
- 本地模型推理依赖 `torch + transformers`，首次加载会比较慢
- 如果当前全局环境存在 `numpy 2.x` 与部分二进制包不兼容的问题，优先使用项目独立环境，并按 `pyproject.toml` 中的 `numpy<2` 安装
- Poe 侧按 OpenAI-compatible 方式接入，默认地址为 `https://api.poe.com/v1`
- 用户画像图谱只保留相对稳定的偏好、目标、身份等信息，不会对每句临时请求都生成噪声事实
