# QiGen（FastAPI 图片生成推理服务）

这是一个基于 FastAPI 的图片生成推理服务，支持在启动时固定选择后端模型：

- **FLUX.2**：使用本地离线权重（默认 `/path/to/models/FLUX.2-dev-bnb-4bit`），text-encoder 与 transformer 均为 bitsandbytes 4bit 权重，VAE 为 bf16，并启用 `pipe.enable_model_cpu_offload()` 以降低显存峰值。
- **Qwen-Image-2512**：使用本地权重目录（由 `QWEN_IMAGE_DIR` 指定），通过 `diffsynth` 的 `QwenImagePipeline` 推理。

服务提供与 OpenAI Images API 风格类似的接口：`POST /v1/images/generations`，返回 base64 编码的图片。

## 环境要求

- Linux + NVIDIA GPU
- CUDA 可用（`torch.cuda.is_available()` 为 true）
- 推荐在项目目录创建虚拟环境：`.venv`

## 安装依赖

创建虚拟环境并安装依赖：

```bash
python3 -m venv .venv
$(pwd)/.venv/bin/python -m pip install -r requirements.txt
```

说明：
- FLUX.2 需要 `diffusers` 与 `bitsandbytes` 支持 4-bit 量化加载。
- 默认启用 FLUX.2 的离线加载（`local_files_only=true`），不会联网下载模型文件。

## 选择后端模型（启动时决定）

服务通过环境变量 `DEFAULT_BACKEND` 在启动时选择默认后端；可选允许按请求 `model` 字段切换（受白名单控制）。

- `DEFAULT_BACKEND=flux2`：默认使用 FLUX.2
- `DEFAULT_BACKEND=qwen`：默认使用 Qwen-Image-2512

相关环境变量：
- `ENABLED_BACKENDS`：允许的后端白名单（默认包含 `flux2,qwen`）
- `ALLOW_REQUEST_MODEL`：是否允许请求里用 `model` 选择后端（默认 true；不在白名单则回退默认后端）

## 启动服务

### 启动 FLUX.2（本地离线权重）

默认本地路径：`/path/to/models/FLUX.2-dev-bnb-4bit`（可通过 `FLUX2_REPO_ID` 覆盖）。

```bash
DEFAULT_BACKEND=flux2 \
FLUX2_REPO_ID=/path/to/models/FLUX.2-dev-bnb-4bit \
FLUX2_LOCAL_FILES_ONLY=true \
$(pwd)/.venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

相关环境变量：
- `FLUX2_REPO_ID`：模型路径（目录内应包含 `text_encoder/ transformer/ vae/ tokenizer/ model_index.json`）
- `FLUX2_LOCAL_FILES_ONLY`：是否强制离线加载（默认 true）
- `FLUX2_DEVICE`：随机数生成器使用的 device（默认 `cuda:0`）

### 启动 FLUX.2（远程 text-encoder，使用 prompt_embeds）

当你希望把 text-encoder 放到远端服务时，可启用远程编码器模式。此模式会用远端返回的 `prompt_embeds` 调用 pipeline。

说明：
- 需要提供 `HF_TOKEN`（或 `HUGGINGFACE_HUB_TOKEN`）。
- 远程端点如果处于 paused/不可用状态，请切回本地 text-encoder 模式（关闭开关即可）。

```bash
DEFAULT_BACKEND=flux2 \
FLUX2_REPO_ID=/path/to/models/FLUX.2-dev-bnb-4bit \
FLUX2_LOCAL_FILES_ONLY=true \
FLUX2_REMOTE_TEXT_ENCODER_ENABLED=true \
FLUX2_REMOTE_TEXT_ENCODER_URL=https://remote-text-encoder-flux-2.huggingface.co/predict \
HF_TOKEN=your_hf_token \
$(pwd)/.venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

### 启动 Qwen-Image-2512

```bash
DEFAULT_BACKEND=qwen \
QWEN_IMAGE_DIR=/path/to/models/Qwen-Image-2512 \
$(pwd)/.venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

相关环境变量：
- `QWEN_IMAGE_DIR`：Qwen-Image-2512 模型目录
- `MAX_CONCURRENCY`：并发数（默认 1）

## API 使用

### 健康检查

```bash
curl -s http://127.0.0.1:8000/health
```

会返回当前后端模型、CUDA 信息、以及生效配置。

### 生成图片

接口：
- `POST /v1/images/generations`
- 兼容：`POST /txt2img`

说明：
- Qwen 后端支持 `negative_prompt`。
- FLUX.2 在当前 diffusers 版本下不支持 `negative_prompt` 参数，传入会被忽略。

一键出图（不依赖 jq/python，纯 shell 落盘 PNG）：

```bash
set -euo pipefail

API_BASE="http://127.0.0.1:8000"
OUT_JSON="resp.json"
OUT_PNG="output.png"

RESP="$(curl -s "${API_BASE}/v1/images/generations" \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "Realistic macro photograph of a hermit crab using a soda can as its shell, partially emerging from the can, captured with sharp detail and natural colors, on a sunlit beach with soft shadows and a shallow depth of field, with blurred ocean waves in the background. The can has the text `BFL + Diffusers` on it and it has a color gradient that start with #FF5733 at the top and transitions to #33FF57 at the bottom.",
    "n": 1,
    "size": "1024x1024",
    "seed": 42,
    "num_inference_steps": 50,
    "cfg_scale": 4,
    "response_format": "b64_json"
  }')"

printf '%s' "${RESP}" > "${OUT_JSON}"

B64="$(printf '%s' "${RESP}" | sed -n 's/.*"b64_json"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
if [ -z "${B64}" ]; then
  echo "failed to parse b64_json from response, saved raw response to ${OUT_JSON}" >&2
  exit 1
fi

printf '%s' "${B64}" | base64 -d > "${OUT_PNG}" 2>/dev/null || printf '%s' "${B64}" | base64 --decode > "${OUT_PNG}"
echo "saved: ${OUT_PNG}"
```

示例（Qwen，推荐 jq 版，最简落盘）：

```bash
curl -s -X POST "http://127.0.0.1:8000/images/generations" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "human, ancient Chinese male, late twenties to thirties, tall stature, lean build, subtly elongated arms, long earlobes, oval face, smooth fair complexion, straight brows, calm eyes, focused gaze, straight nose, natural lip color, clean-shaven, black hair, simple topknot, upright posture, calm expression, benevolent demeanor, restrained emotion, trustworthy gaze, composed presence, ancient China, Three Kingdoms era, historical realism, cinematic but natural lighting, natural color grading, shallow depth of field, 85mm portrait, high-detail skin texture, ultra realistic, warm natural skin tone, no visible makeup, natural lip color, no beauty filter, no green tint",
    "negative_prompt": "opera makeup, stage makeup, idol style, fantasy xianxia, anime, cartoon, 3d render, plastic skin, over-saturated, beauty filter, green skin, red lipstick, low resolution, blurry, bad anatomy, extra fingers, extra limbs, deformed face, asymmetrical eyes, distorted hands, waxy skin",
    "seed": 42,
    "num_inference_steps": 30,
    "cfg_scale": 7.5,
    "size": "1024x1024",
    "n": 1,
    "response_format": "b64_json"
  }' \
  | jq -r '.data[0].b64_json' \
  | base64 --decode > liubei.png
```

如果没有安装 jq，请使用上面的“纯 shell 落盘 PNG”脚本。

## 常见问题

### 1) uvicorn 找不到

请使用项目虚拟环境运行：

```bash
$(pwd)/.venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

### 2) FLUX.2 离线加载失败

确认 `FLUX2_REPO_ID` 指向的目录包含：
- `text_encoder/`
- `transformer/`
- `vae/`
- `tokenizer/`
- `model_index.json`

并确保 `FLUX2_LOCAL_FILES_ONLY=true` 时不缺文件。

### 3) 4bit 量化相关报错（bitsandbytes/triton）

FLUX.2 4bit 量化需要 bitsandbytes 的较新版本；若出现与 triton 相关的导入报错，重新安装 requirements.txt 以对齐版本：

```bash
$(pwd)/.venv/bin/python -m pip install -r requirements.txt
```
