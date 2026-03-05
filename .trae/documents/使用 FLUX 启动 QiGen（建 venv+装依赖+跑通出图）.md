## 前置检查（避免踩坑）
- **Python 版本**：建议用 Python 3.10/3.11 创建虚拟环境（bitsandbytes/torch 对 3.13 兼容性经常不稳定）。
- **GPU/CUDA**：需要 NVIDIA GPU；确保 `nvidia-smi` 正常且 CUDA 驱动可用。
- **本地权重目录**：确认 `FLUX2_REPO_ID` 指向的目录包含：`text_encoder/ transformer/ vae/ tokenizer/ model_index.json`。

## 1) 创建虚拟环境（项目根目录）
- 使用系统中你期望的 Python（推荐 3.10/3.11）：
  - `python3.11 -m venv .venv`（或 `python3.10 -m venv .venv`）
- 激活或直接用解释器：
  - `./.venv/bin/python -m pip install -U pip wheel setuptools`

## 2) 安装依赖
- 直接安装项目锁定依赖：
  - `./.venv/bin/python -m pip install -r requirements.txt`
- 若遇到 **torch/bitsandbytes 安装失败**：
  - 先安装与你 CUDA 对应的 torch（常见做法是从 PyTorch 官方 index 安装匹配 CUDA 的 wheel），再 `pip install -r requirements.txt`。

## 3) 以 FLUX 后端启动（使用新工程化配置）
- 现在项目以 `DEFAULT_BACKEND`/`ENABLED_BACKENDS` 控制后端：
  - 启动命令（示例）：
    - `DEFAULT_BACKEND=flux2`
    - `ENABLED_BACKENDS=flux2,qwen`
    - `FLUX2_REPO_ID=/path/to/models/FLUX.2-dev-bnb-4bit`
    - `FLUX2_LOCAL_FILES_ONLY=true`
    - `PRELOAD_DEFAULT_BACKEND=true`（建议第一次跑通时打开，能尽早暴露依赖/权重问题）
  - 运行：`./.venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000`

## 4) 验证服务与出图
- 健康检查：`curl -s http://127.0.0.1:8000/health`
  - 期待：`model` 显示 `flux2`，且 `config.backend.loaded=true`（若预热开启）。
- 出图请求：`POST /v1/images/generations`（携带 `seed/steps/cfg_scale/size`）
  - 从响应里取 `.data[0].b64_json`，base64 解码保存 png。

## 5) 常见问题快速定位
- **启动时报 diffusers Flux2Pipeline 缺失**：项目已做兼容（Flux2Pipeline/FluxPipeline），但如果 diffusers 版本过旧仍可能失败；优先确保 `diffusers==0.36.0` 已安装到该 venv。
- **local_files_only 下缺文件**：检查 `FLUX2_REPO_ID` 指向目录结构是否完整。
- **bitsandbytes/triton 报错**：通常是 Python/CUDA/torch/bnb 版本组合不匹配；按“先装匹配 CUDA 的 torch，再装 requirements”处理。

## 我确认后将执行的动作（在你的环境里真实跑通）
1. 用合适的 Python 创建 `.venv` 并安装 requirements。
2. 用 `DEFAULT_BACKEND=flux2` + 你的 `FLUX2_REPO_ID` 启动服务。
3. 调用 `/health` 与 `/v1/images/generations`，把返回的 b64 解码落盘，确认 png 可打开。
4. 若失败，基于报错自动修复（依赖/配置/路径），并复测直到出图成功。