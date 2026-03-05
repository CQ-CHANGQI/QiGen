## 目标与范围
- 将对外“项目/服务名称”统一改为 **QiGen**（日志、FastAPI title、README 等）。
- 不改代码依赖库名（如 Python 包 `diffsynth`、`diffusers`），只改展示/文档中的品牌文案。
- 仓库目录名统一为 `/home/adt/QiGen`，并同步更新路径相关引用。

## 代码改动
- 更新 [config.py](file:///home/adt/QiGen/app/core/config.py)：
  - `PROJECT_NAME` 默认值改为 `QiGen`。
  - 增加 `PROJECT_NAME = os.getenv("PROJECT_NAME", "QiGen")`，允许通过环境变量覆盖。
- 校验 [main.py](file:///home/adt/QiGen/main.py) 与路由：
  - 由于已使用 `settings.PROJECT_NAME`，不需要改逻辑；只需确认启动日志与 OpenAPI 标题变为 QiGen。

## 文档改动
- 更新 [README.md](file:///home/adt/QiGen/README.md)：
  - 标题与首段描述改为 QiGen。
  - 将出现的“DiffSynth … Inference Server”等项目名文案替换为 QiGen（保留 `diffsynth` 作为依赖说明，不改库名）。
  - 将示例中的硬编码路径改成更通用写法（例如 `$(pwd)/.venv/bin/python`），提升可移植性。

## 其它仓库文件（保证“完整”）
- 更新 [server.py.bak](file:///home/adt/QiGen/backup/server.py.bak) 中的旧服务标题为 QiGen（避免旧名继续传播）。
- （可选但默认会做）更新 `.idea` 中的模块/项目展示名从 `bm` 改为 `QiGen`，仅改名字字段，不移动文件夹。

## 验证
- 运行静态检查：`python -m py_compile` 覆盖改动文件。
- 启动服务后访问 `/health` 与 OpenAPI（`/docs`）确认标题/日志展示为 QiGen。
