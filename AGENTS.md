# SuperMew Agent Notes

## 先看这些
- 先读 `README.md`、`pyproject.toml`、`docker-compose.yml`；这个仓库没有 CI、lint、typecheck 或 pytest 配置可作为额外真相来源。

## 运行与依赖
- 这是单仓库 Python 项目，依赖由 `uv` 管理；在仓库根目录执行 `uv sync`。
- 启动后端前先在根目录执行 `docker compose up -d`；它同时拉起 Postgres、Redis、Milvus、MinIO、Attu，数据写到已忽略的 `volumes/`。
- 根目录 `.env` 是默认配置源；多个后端模块在 import 时直接 `load_dotenv()` 并读取模型、Milvus、数据库、Redis、JWT 等环境变量。
- `backend/rag_pipeline.py` 里的 `GRADE_MODEL` 默认值还是 `gpt-4.1`；如果接的是阿里云百炼这类 OpenAI 兼容服务，别依赖默认值，显式在 `.env` 里写上受支持的模型名（例如 `MODEL=qwen-plus`、`GRADE_MODEL=qwen-turbo`）。

## 启动命令
- 最稳妥的启动方式是在仓库根目录执行 `uv run python backend/app.py`。
- 如果要热重载，切到 `backend/` 目录后执行 `uv run uvicorn app:app --host 0.0.0.0 --port 8000 --reload`。
- 不要照 README 里的 `uvicorn backend.app:app` 猜着用；当前 `backend/app.py` 还是 `import api` / `from database import ...` 这类顶层导入，从仓库根按包路径启动会直接导入失败。

## 架构边界
- 真实应用入口是 `backend/app.py`；它在启动时调用 `init_db()`，直接执行 `Base.metadata.create_all(...)`，仓库里没有迁移系统。
- 路由集中在 `backend/api.py`：鉴权、会话、聊天、文档上传/删除都在这里，不要去 `frontend/` 找业务入口。
- `backend/agent.py` 负责 LangChain agent、流式输出和会话持久化；缓存走 Redis，历史消息和会话元数据走 PostgreSQL。
- RAG 主链路在 `backend/rag_pipeline.py`、`backend/rag_utils.py`、`backend/tools.py`；这里实现 Hybrid Search、rerank、auto-merge 和 SSE 的检索步骤推送。
- `frontend/` 是直接由 FastAPI 挂载的静态 Vue 3 CDN 页面，不是 Node/打包器项目。
- `langchain-study/` 是学习/实验代码，不是线上应用路径。

## 接口与数据约束
- 除注册/登录外，聊天、会话、文档接口都依赖 Bearer Token；文档接口还要求管理员身份。
- 管理员账号不是默认存在；只有 `POST /auth/register` 传入匹配的 `ADMIN_INVITE_CODE` 才会创建 `admin`。
- 上传文档只支持 `pdf`、`doc`、`docx`、`xls`、`xlsx`；同名上传会先删旧的 Milvus 向量和父块记录再重建。
- 删除文档接口只删向量库和父块记录，不删 `data/documents/` 下的原文件；`data/` 本身已被 `.gitignore` 忽略。

## 验证现实
- 仓库里没有现成的 lint / typecheck / pytest 命令；不要编造 `pytest`、`ruff`、`mypy` 之类默认流程。
- 现有唯一接近正式评估的脚本是 `test_langsmith_eval.py`；运行方式是 `uv run python test_langsmith_eval.py`，但它依赖 LangSmith 配置和名为 `RAG` 的数据集。
- 做功能验证时，优先走真实接口流：先起 Docker 依赖和 `.env`，再验证登录、`/chat/stream`、文档上传/删除这几条主链路。
