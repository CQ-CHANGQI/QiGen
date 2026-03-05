## 目标
- 把“多模型支持”从目前的 if/elif 分支，升级为可插拔、可扩展、可测试的后端架构。
- 在不破坏现有 API（/v1/images/generations、/health、/txt2img）的前提下，让接入新大模型变成“新增一个后端 + 注册”，而不是改动入口/路由多处代码。

## 现状要点（基于代码现状）
- 模型选择逻辑散落在入口预热与路由两处以上：[main.py](file:///home/adt/QiGen/main.py#L10-L30)、[routes.py](file:///home/adt/QiGen/app/api/routes.py#L12-L75)
- 路由层直接依赖具体实现（Qwen/FLUX2 service），新增模型会导致 routes 持续膨胀：[routes.py](file:///home/adt/QiGen/app/api/routes.py#L1-L8)
- 两个 service 有重复逻辑（size 解析/对齐、并发控制），且全局单例不利于测试隔离：[model_service.py](file:///home/adt/QiGen/app/services/model_service.py#L10-L60)、[flux2_service.py](file:///home/adt/QiGen/app/services/flux2_service.py#L23-L53)

## 核心设计模型（工程化落地）
### 1) Strategy + Registry（后端策略 + 注册表）
- 定义统一接口 `ImageBackend`（Protocol/ABC）：
  - `name`/`capabilities`
  - `load()`（懒加载/预热）
  - `generate(request)->List[PIL.Image]`
  - `health()->dict`
- 建立 `BackendRegistry`：`register(name, factory)`；新增模型只需实现 backend 并注册。

### 2) BackendManager（生命周期与资源管理）
- 统一处理：
  - 并发限流（每个 backend 一个 semaphore，可配置）
  - 模型加载锁（避免并发触发重复 load）
  - 可选的缓存策略：仅默认后端常驻；其他后端按需加载 + LRU/TTL 卸载（解决“多模型同时加载显存爆炸”）。

### 3) 依赖注入（DI）让路由只依赖接口
- 在 FastAPI 路由中通过 `Depends(get_backend_manager)` 获取 manager。
- 在 `generate_image()` 内用统一选择策略：
  - 默认用 `DEFAULT_BACKEND`（替代当前 ACTIVE_MODEL）
  - 允许按请求 `request.model` 选择，但仅在 `ENABLED_BACKENDS` 白名单内（满足“多模型”与“可控”）。

### 4) 显式能力（Capabilities）处理模型差异
- 用 `capabilities` 描述：是否支持 `negative_prompt`、是否支持 `width/height`、是否支持 `url` 返回等。
- 在进入 backend 前做一次参数规范化/降级策略（避免每个 backend 自己打补丁）。

## 配置工程化（建议从 os.getenv 升级）
- 引入 `pydantic-settings`（与当前 pydantic v2 生态匹配）做 Settings：
  - `DEFAULT_BACKEND`
  - `ENABLED_BACKENDS=[...]`
  - 每个 backend 的路径/设备/dtype/concurrency 等分组配置
- 把“校验”从 import-time 改到 lifespan startup：启动时失败就明确报错，但不会影响仅导入模块的脚本/测试。

## 目录结构建议（逐步迁移，不要求一次到位）
- `app/backends/`：每个模型一个 backend（qwen_backend.py、flux2_backend.py…）
- `app/core/registry.py`：注册表与 BackendManager
- `app/core/settings.py`：pydantic settings
- `app/utils/size.py`：统一 size 解析/对齐
- 路由层只 import `get_backend_manager` 和 schema

## 工程化配套（让它“像一个产品”）
- **可观测性**：统一日志字段（backend、seed、size、steps、request_id），为后续 metrics/tracing 留接口。
- **测试**：
  - 单测：registry/选择策略/size 解析/能力降级
  - 集成测：用 DummyBackend 验证路由与响应结构
- **交付形态**：补齐 `.env.example`、启动说明、可选 Dockerfile（仅在你需要容器化时加）。

## 我将如何改代码（确认后直接实施）
1. 新增后端接口、注册表与 BackendManager，并把 size 解析抽到公共 utils。
2. 把 Qwen 与 FLUX2 的现有 service 逻辑迁到两个 backend 实现（或先包一层 adapter），并注册。
3. 改造 main.py 与 routes.py：使用 manager 选择后端，删除分支重复代码。
4. 将配置迁移到 pydantic-settings，并把校验移到 startup。
5. 增加最小测试集（DummyBackend + 关键策略单测），保证未来接入更多模型不回归。

确认后我会按上述步骤提交一组可审阅的改动，让这个项目具备“多大模型、可插拔、可治理”的工程化骨架。