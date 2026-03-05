## 目标
- 将用户提供的 FLUX.2 + 4bit 文本编码器/DiT 推理代码无缝集成到当前 FastAPI 项目中，作为“第二套模型服务”，与现有 Qwen-Image-2512 并存。
- 保持现有 /v1/images/generations 接口不变，通过请求体的 model 字段进行多模型分流（默认仍走现有 Qwen 服务；当 model=flux2 时走新管线）。

## 依赖与环境
- 新增依赖：
  - diffusers (建议 >=0.31，用于 Flux2Pipeline)
  - bitsandbytes (用于 bnb-4bit 权重量化加载)
  - scipy（diffusers 某些调度器依赖）
- 现有依赖已满足：torch、transformers、accelerate、safetensors、sentencepiece、huggingface_hub、Pillow。
- 说明：
  - 采用 repo: diffusers/FLUX.2-dev-bnb-4bit，默认 bfloat16 计算；text-encoder 与 DiT 为 4bit，VAE 维持 bf16。
  - 需要可用 CUDA（device 默认 cuda:0）；若无 GPU，将在启动时给出清晰错误日志。

## 新服务实现（app/services/flux2_service.py）
- 单例服务结构与并发控制沿用 [model_service.py](file:///home/adt/QiGen/app/services/model_service.py) 模式：
  - _semaphore 受 settings.MAX_CONCURRENCY 控制；
  - 懒加载：首次生成时或在应用启动 lifespan 中可预加载；
  - get_cuda_info 复用现有实现风格。
- 加载逻辑：
  - from transformers import Mistral3ForConditionalGeneration
  - from diffusers import Flux2Pipeline, AutoModel
  - text_encoder = Mistral3ForConditionalGeneration.from_pretrained(repo_id, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="cpu")
  - dit = AutoModel.from_pretrained(repo_id, subfolder="transformer", torch_dtype=torch.bfloat16, device_map="cpu")
  - pipe = Flux2Pipeline.from_pretrained(repo_id, text_encoder=text_encoder, transformer=dit, torch_dtype=torch.bfloat16)
  - pipe.enable_model_cpu_offload()
- 生成接口：generate(prompt, seed, num_inference_steps, guidance_scale, n, size…)
  - 与现有 service 参数对齐，内部：
    - 使用 torch.Generator(device).manual_seed(seed+i)
    - 调用 pipe(prompt=..., num_inference_steps=..., guidance_scale=..., generator=...)
    - 返回 PIL Image 列表，便于路由层复用现有 Base64 编码逻辑。
  - 负向提示与宽高：若 Flux2Pipeline 支持 negative_prompt、width/height，则直传；不支持时自动降级为最小调用参数，并记录日志。

## 路由集成（app/api/routes.py）
- 在 generate_image 中基于 request.model 分流：
  - model in {"flux2", "flux.2", "flux2-dev"} → 调用 flux2_service.generate(...)；
  - 否则沿用现有 model_service（Qwen）。
- 响应结构保持不变：ImageGenerationResponse，支持 b64_json。
- /txt2img 兼容路径复用上述逻辑。

## 配置项（app/core/config.py）
- 新增：
  - FLUX2_REPO_ID（默认 "diffusers/FLUX.2-dev-bnb-4bit"）
  - FLUX2_DEVICE（默认 "cuda:0"）
  - FLUX2_DTYPE（默认 torch.bfloat16）
- 依旧使用 MAX_CONCURRENCY 控制并发；保持日志体系不变。

## 预加载与生命周期（main.py）
- 在 lifespan 启动阶段，尝试调用 flux2_service.load_model()（失败不阻断服务，记录错误），与现有预热策略一致。

## 需求变更最小化
- 不移除或修改当前 Qwen 服务与接口；仅增加新服务与简单分流逻辑。
- 不破坏现有客户端；要使用 FLUX.2 时，仅需在请求体将 model 设为 "flux2"。

## 验证方式
- 依赖安装后本地启动：uvicorn main:app --host 0.0.0.0 --port 8000
- 健康检查：GET /health（显示 CUDA 信息与多模型可用性）
- 生成测试（示例）：
  - POST /v1/images/generations
  - body:
    {
      "prompt": "Realistic macro photograph of a hermit crab...",
      "model": "flux2",
      "n": 1,
      "num_inference_steps": 50,
      "cfg_scale": 4,
      "seed": 42,
      "response_format": "b64_json"
    }
- 返回 b64_json，可在前端解码并保存 PNG；日志中应看到 GPU/CPU offload 信息。

## 可能风险与缓解
- 首次下载权重体积大：建议预先配置 HF 缓存目录或离线权重。
- VRAM/显存：即便 4bit，仍需较多显存；已启用 CPU offload 降低峰值。
- 依赖兼容：transformers==5.x 已存在，计划添加 diffusers 与 bitsandbytes；若环境缺失 CUDA 驱动或 BNB 不可用，将在加载时给出可读错误并提示回退方案（仅 CPU 不推荐）。
