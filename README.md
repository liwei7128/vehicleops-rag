# VehicleOps-RAG

基于 RAG 的智能车辆运维知识助手 — 结合检索增强生成与 AI Agent 技术，为车辆运维场景提供智能问答与故障诊断支持。

## 技术栈

- **RAG 管线**：LangChain + FAISS + 混合检索（语义 + BM25）
- **AI Agent**：LangGraph + ReAct 推理模式
- **服务架构**：FastAPI 微服务 + Docker 容器化
- **嵌入模型**：OpenAI text-embedding-ada-002 / BGE-small-zh

## 项目结构

```
vehicleops-rag/
├── app/
│   ├── main.py              # FastAPI 入口
│   ├── config.py             # 配置管理
│   ├── rag/                  # RAG 管线模块
│   │   ├── document_loader.py  # 文档加载与切分
│   │   ├── embedding.py        # 向量化与向量库
│   │   ├── retriever.py        # 混合检索器
│   │   └── chain.py            # RAG 推理链
│   ├── agent/                # AI Agent 模块
│   │   ├── tools.py            # Agent 工具集
│   │   ├── memory.py           # 对话记忆管理
│   │   └── workflow.py         # ReAct Agent 工作流
│   └── api/                  # API 路由
│       ├── schemas.py
│       ├── routes_rag.py
│       └── routes_agent.py
├── data/manuals/             # 车辆运维文档
├── scripts/ingest.py         # 文档导入脚本
├── requirements.txt
├── pyproject.toml
├── Dockerfile
└── docker-compose.yml
```

## 快速开始

### 1. 环境配置

```bash
# 创建虚拟环境（使用 uv）
uv venv
source .venv/bin/activate  # Linux/Mac
# 或 .venv\Scripts\activate  # Windows

# 安装依赖
uv pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env，填入你的 OPENAI_API_KEY
```

### 2. 导入文档

```bash
python scripts/ingest.py --data-dir ./data/manuals
```

### 3. 启动服务

```bash
python -m app.main
# 或使用 Docker：
docker-compose up
```

访问 http://localhost:8000/docs 查看 API 文档

### 4. 使用 API

**RAG 问答：**
```bash
curl -X POST http://localhost:8000/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "发动机无法启动的常见原因有哪些？"}'
```

**AI Agent 对话：**
```bash
curl -X POST http://localhost:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "我的车故障码显示P0301，怎么办？"}'
```

## 核心特性

| 特性 | 说明 |
|------|------|
| **RAG 管线** | 多层级文档切分 + 语义/关键词混合检索 |
| **AI Agent** | ReAct 推理模式，集成知识库/故障码/诊断工具 |
| **对话记忆** | SummaryMemory 压缩式多轮对话管理 |
| **微服务架构** | RAG 服务与 Agent 服务解耦，可独立扩展 |
| **双嵌入支持** | OpenAI API 或本地 BGE 模型 |
