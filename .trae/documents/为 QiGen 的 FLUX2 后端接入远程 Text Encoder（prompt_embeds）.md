## 你给的参考代码要点（怎么映射到 QiGen）
- 你示例里走的是：**远程 text-encoder** 把 `prompt -> prompt_embeds`，本地只跑 `Flux2Pipeline(...).images`。
- 现有 QiGen 的 FLUX2 后端是 **本地加载 text_encoder + DiT**，并用 `pipe(prompt=...)` 生成：[flux2_backend.py](file:///home/adt/QiGen/app/backends/flux2_backend.py#L41-L135)
- 目标改造：在 FLUX2 后端增加一种模式：
  - `text_encoder=None` 初始化 pipeline（避免本地 text-encoder 开销）
  - `generate()` 时改用 `pipe(prompt_embeds=..., ...)`

## 重要现状说明
- 你引用的远程端点目前显示为 **paused**，也就是：即使我们把代码接好，运行时远程请求也可能直接失败，直到 space/服务被维护者重启。

## 方案设计（工程化，不破坏现有本地模式）
### 1) 增加配置开关（默认关闭）
在 [settings.py](file:///home/adt/QiGen/app/core/settings.py) 增加：
- `FLUX2_REMOTE_TEXT_ENCODER_ENABLED: bool`（默认 false）
- `FLUX2_REMOTE_TEXT_ENCODER_URL: str`（默认使用你给的 URL）
- `FLUX2_REMOTE_TIMEOUT_S: int`（比如 60）
- `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN`（不写进日志，只读取）

### 2) Flux2Backend 支持两种加载路径
修改 [flux2_backend.py](file:///home/adt/QiGen/app/backends/flux2_backend.py)：
- **本地模式（保持现状）**：加载 `Mistral3ForConditionalGeneration` + `AutoModel` + pipeline。
- **远程编码器模式**：
  - pipeline 初始化时 `text_encoder=None`（只加载 transformer/vae/tokenizer 等必要组件）
  - 增加 `_remote_text_encoder(prompt|prompts)->torch.Tensor`：
    - `requests.post(url, json={"prompt": prompts}, headers={Authorization: Bearer token})`
    - `torch.load(io.BytesIO(resp.content), map_location='cpu')` 再 `.to(self._device)`
  - `generate()` 里：
    - `prompt_embeds = remote_text_encoder(params.prompt)`
    - 调用 `pipe(prompt_embeds=prompt_embeds, ...)`

### 3) 鉴权与安全
- token 读取优先级：`HF_TOKEN`/`HUGGINGFACE_HUB_TOKEN` > `huggingface_hub.get_token()`
- 任何日志都不输出 token。
- 远程请求失败时给出清晰错误（HTTP 状态码/响应体摘要），方便排查“paused/401/429”。

### 4) 并发与性能（避免把远程 encoder 打爆）
- 复用现有 `Semaphore(max_concurrency)`；远程 encoder 与生成共享同一把 semaphore（或拆分两把，先简单共享）。
- 可选：对 prompt 做一个小型 LRU cache（同 prompt 命中直接复用 embedding），但先不做以保证简单。

### 5) 对外 API 行为
- API 仍然是 `prompt` 输入，不要求用户自己传 `prompt_embeds`。
- `negative_prompt` 仍保持“不支持并忽略”的行为（与你当前后端一致）。
- `/health` 增加字段展示当前是否启用远程 encoder 以及 URL（不含 token）。

## 我确认后会做的改动清单
1. 更新 `Settings` 与 `build_registry()`：把远程 encoder 配置注入 `Flux2Backend`。
2. 改造 `Flux2Backend`：实现远程 text-encoder 分支 + `prompt_embeds` 推理路径。
3. 更新 README：补充如何启用远程编码器（环境变量示例）。
4. 添加一个单测：验证“远程模式下 generate 走 prompt_embeds 分支”——用 monkeypatch/stub 掉 requests（只测逻辑，不打真实网络）。

## 启用示例（改造完成后）
- 本地权重仍指向你的离线目录：
  - `DEFAULT_BACKEND=flux2`
  - `FLUX2_REPO_ID=/home/adt/models/FLUX.2-dev-bnb-4bit`
- 远程编码器开关：
  - `FLUX2_REMOTE_TEXT_ENCODER_ENABLED=true`
  - `FLUX2_REMOTE_TEXT_ENCODER_URL=https://remote-text-encoder-flux-2.huggingface.co/predict`
  - `HF_TOKEN=...`

确认后我会按上述清单提交代码改造；由于远程端点当前是 paused，代码会做到“可用时自动启用；不可用时给出明确错误并可切回本地模式”。