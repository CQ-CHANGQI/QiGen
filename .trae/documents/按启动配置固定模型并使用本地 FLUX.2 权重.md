## 需求理解
- 按官方示例方式加载 FLUX.2：text_encoder + transformer 都是 bnb-4bit 权重；VAE 仍为 bf16；并通过 pipe.enable_model_cpu_offload() 确保显存约 20GB 场景可跑。
- 项目启动时就决定使用哪个模型（FLUX.2 或现有 Qwen-Image-2512），运行期间不再按每个请求切换。
- 你的 FLUX.2 权重已离线在本地：/path/to/models/FLUX.2-dev-bnb-4bit，启动时必须走本地加载且不联网。

## 代码调整点
### 1) 配置：新增“启动固定模型”开关 + 本地模型路径默认值
- 修改 [config.py](file:///home/adt/QiGen/app/core/config.py)：
  - 新增 ACTIVE_MODEL（环境变量 ACTIVE_MODEL），取值：flux2 / qwen
  - 将 FLUX2_REPO_ID 默认值改为本地目录：/path/to/models/FLUX.2-dev-bnb-4bit
  -（可选但推荐）新增 FLUX2_LOCAL_FILES_ONLY（默认 true），用于 from_pretrained(..., local_files_only=True) 强制离线。

### 2) FLUX.2 服务：严格按官方示例 + 离线加载
- 修改 [flux2_service.py](file:///home/adt/QiGen/app/services/flux2_service.py)：
  - 保持官方模式：
    - Mistral3ForConditionalGeneration.from_pretrained(model_dir, subfolder="text_encoder", device_map="cpu")
    - AutoModel.from_pretrained(model_dir, subfolder="transformer", device_map="cpu")
    - Flux2Pipeline.from_pretrained(model_dir, text_encoder=..., transformer=..., torch_dtype=bf16)
    - pipe.enable_model_cpu_offload()
  - 增加本地路径存在性校验（/path/to/models/FLUX.2-dev-bnb-4bit 必须有 text_encoder/transformer/vae/tokenizer/model_index.json 等；已确认目录结构存在）。
  - 所有 from_pretrained 调用增加 local_files_only=True（或由配置控制），避免触发 Hugging Face 网络请求。

### 3) 启动生命周期：只预热“选定模型”
- 修改 [main.py](file:///home/adt/QiGen/main.py)：
  - 根据 settings.ACTIVE_MODEL：
    - flux2：只 load flux2_service
    - qwen：只 load model_service
  - 未被选中的模型不加载、不占用显存。

### 4) 路由层：不再按请求体 model 分流，改为固定后端
- 修改 [routes.py](file:///home/adt/QiGen/app/api/routes.py)：
  - generate_image() 内不再读取 request.model 来决定服务；直接根据 settings.ACTIVE_MODEL 调用对应 service。
  - /health 返回的 model 字段改为当前 active 的模型名，并返回对应 service 的 cuda_info。

### 5) Schema（兼容处理）
- 修改 [image.py](file:///home/adt/QiGen/app/schemas/image.py)：
  - 保留 model 字段以兼容旧客户端，但文档描述改为“仅用于兼容，实际由 ACTIVE_MODEL 决定”。
  -（可选）如果 request.model 与 ACTIVE_MODEL 不一致，记录日志但不报错。

## 使用方式（启动时选择模型）
- 使用 FLUX.2（本地离线）：
  - ACTIVE_MODEL=flux2
  - FLUX2_REPO_ID=/path/to/models/FLUX.2-dev-bnb-4bit
- 使用 Qwen：
  - ACTIVE_MODEL=qwen
  - QWEN_IMAGE_DIR=/path/to/models/Qwen-Image-2512

## 验证步骤
- 启动服务后：
  - GET /health：确认返回 model=flux2 或 qwen，且 cuda_info 正常。
  - POST /v1/images/generations：无需传 model 字段也能生成；传了也不会影响路由。
- 离线验证：启动日志中不应出现下载/联网行为；若 local_files_only=true 且文件缺失，会直接报清晰错误。

## 风险与处理
- bitsandbytes / CUDA 兼容问题：加载 4bit 权重会在启动时暴露错误；会明确提示依赖缺失或 CUDA 不可用。
- 显存波动：已启用 enable_model_cpu_offload，且启动时只加载一个模型，避免双模型占用。
