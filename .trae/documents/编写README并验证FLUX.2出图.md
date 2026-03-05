## README 文档内容
- 新建 README.md（仓库根目录），用中文写清项目定位：FastAPI 图片生成服务，支持两种后端：
  - FLUX.2（本地离线权重 /path/to/models/FLUX.2-dev-bnb-4bit，4bit text-encoder + 4bit transformer + bf16 VAE，enable_model_cpu_offload）
  - Qwen-Image-2512（本地权重目录由 QWEN_IMAGE_DIR 指定）
- 说明接口：
  - GET /health
  - POST /v1/images/generations（以及 /txt2img 兼容路由）
  - 请求/响应字段说明（prompt、n、size、seed、num_inference_steps、cfg_scale、negative_prompt、response_format=b64_json）
  - 说明 request.model 仅兼容保留，实际由 ACTIVE_MODEL 在启动时决定。
- 写清环境与依赖要点：
  - 在项目目录创建虚拟环境 .venv（例如 `$(pwd)/.venv/bin/python`）
  - CUDA 必需；FLUX.2 的关键依赖版本（diffusers==0.36.0、bitsandbytes>=0.46.1 等）
  - 离线模式：FLUX2_LOCAL_FILES_ONLY=true
- 给出两种模型的启动命令：
  - FLUX.2 启动示例（ACTIVE_MODEL=flux2 + FLUX2_REPO_ID 指向本地目录）
  - Qwen 启动示例（ACTIVE_MODEL=qwen + QWEN_IMAGE_DIR）
- 给出调用示例：
  - curl 调用 /health
  - curl 调用 /v1/images/generations
  - 提供一个“把 b64_json 保存成 png”的最小 Python 片段（或 bash + python -c），方便用户落盘验证。
- 增加常见问题排查：uvicorn 找不到/未走 .venv、bitsandbytes/triton 报错、local_files_only 下缺文件等。

## FLUX.2 出图验证
- 使用 .venv 启动服务（ACTIVE_MODEL=flux2、FLUX2_LOCAL_FILES_ONLY=true、FLUX2_REPO_ID=/path/to/models/FLUX.2-dev-bnb-4bit）。
- 先请求 /health，确认：model=FLUX.2-dev-bnb-4bit，local_files_only=true，CUDA 可用。
- 发送官方示例 prompt 到 POST /v1/images/generations（num_inference_steps=50、cfg_scale=4、seed=42）。
- 将返回的 b64_json 解码保存为 png（例如 flux2_output.png），并检查文件存在且可打开。
- 如生成失败，基于日志定位（CUDA、bitsandbytes、权重路径、显存）并修复后重测。
