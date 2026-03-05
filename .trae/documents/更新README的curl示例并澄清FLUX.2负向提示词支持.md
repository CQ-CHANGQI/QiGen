## 结论（为什么 FLUX.2 看起来没有 negative_prompt）
- 你当前环境使用的 diffusers 0.36.0 中，`Flux2Pipeline.__call__` 的参数列表**不包含** `negative_prompt`（它走的是 embedded guidance / guidance_scale 机制），因此负向提示词不会像 SD 那样工作。
- 目前我们服务层虽然接收 `negative_prompt` 字段，但对 FLUX.2 会因参数不支持而被自动忽略（之前实现里会触发一次 TypeError fallback）。

## 需要做的修改
### 1) README：替换/补充更“简单”的 curl（纯 shell 落盘 PNG）
- 在 [README.md](file:///home/adt/QiGen/README.md) 的“生成图片”部分：
  - 增加一段你给的 **Qwen 示例**（包含 `negative_prompt`、`cfg_scale`、`size`、`seed`）
  - 提供两种落盘方式：
    - **推荐版（需要 jq）**：`| jq -r '.data[0].b64_json' | base64 --decode > xxx.png`
    - **纯 shell 兼容版（不依赖 jq/python）**：用 `sed` 提取 `b64_json` 再 `base64 --decode` 落盘
  - 将“FLUX.2 一键出图”示例明确写为：`negative_prompt` 字段会被忽略（或不出现），并保留同样的纯 shell 落盘方式。

### 2) 服务端：避免 FLUX.2 每次请求都走 TypeError fallback
- 修改 [flux2_service.py](file:///home/adt/QiGen/app/services/flux2_service.py)：
  - 不再向 `Flux2Pipeline.__call__` 传 `negative_prompt` 参数（因为确实不支持）。
  - 保持接口层仍接收 `negative_prompt`，但对 FLUX.2 明确忽略，并在首次启动/首次请求时打印一次提示（避免刷屏）。

## 验证方式
- 启动服务后：
  - 用 README 新增的 Qwen curl / FLUX.2 curl 分别请求，确认能生成并成功保存 PNG。
  - 确认 FLUX.2 请求日志不再出现 fallback 的 TypeError 警告。
