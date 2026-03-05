## 现状扫描结论（需要适配点）
- **旧项目名 bm 残留（IDE 配置）**：主要在 [.idea/workspace.xml](file:///home/adt/QiGen/.idea/workspace.xml#L79-L165)（Run 配置 `<module name="bm"/>`、coverage 文件名 `coverage/bm$*.coverage`、以及临时 Run 配置指向不存在的 `server.py`）。
- **旧目录路径残留（虚拟环境与内部文档）**：
  - `.venv` 中大量脚本 shebang 与激活脚本硬编码绝对路径（例如 `/path/to/QiGen/.venv`），目录改名后会直接失效。
  - `.trae/documents/*.md` 中存在指向旧目录的 `file://...` 链接与文字描述（不影响运行，但会持续传播旧路径）。
- **与改名无关但建议顺手修正（可移植性/仓库卫生）**：
  - [app/core/config.py](file:///home/adt/QiGen/app/core/config.py#L4-L35) 与 [README.md](file:///home/adt/QiGen/README.md#L1-L66) 里存在 `/home/adt/models/...` 这类硬编码路径。
  - 仓库当前包含 `.venv/`、`__pycache__/`、输出图片与 `resp_*.json` 等本地/产物内容（见目录根部与子目录）。

## 适配目标
- 仓库在目录名变为 `QiGen` 后，不再依赖旧目录名才能正常开发/启动。
- 仓库内不再残留旧项目名 `bm`（至少在会影响开发体验/运行的配置中清理干净）。

## 实施计划（确认后我会直接落地修改）
### 1) IDE 配置清理与改名
- 从版本库中移除 `.idea/workspace.xml`（该文件为本地状态，且含旧模块名/无效 Run 配置）。
- 删除遗留的旧模块文件 `.idea/bm.iml`（当前实际模块是 `.idea/QiGen.iml`，见 [.idea/modules.xml](file:///home/adt/QiGen/.idea/modules.xml#L4-L6)）。
- 如你希望保留可共享的 Run 配置：改用 `.idea/runConfigurations/*.xml`（可选）；否则保持仓库中只留必要的 `.idea` 文件。

### 2) 处理 `.venv` 的目录改名适配（推荐做法：移出版本库）
- **推荐**：将 `.venv/` 从仓库中删除并加入根 `.gitignore`，避免“目录改名=虚拟环境全坏”的问题。
- 更新 README：把“项目自带虚拟环境”表述改为“在项目目录创建虚拟环境”，并补充创建命令（例如 `python -m venv .venv`）与安装依赖步骤。
- （备选方案，不推荐）若必须保留 `.venv/`：全量替换 `.venv/bin/*` 中硬编码的绝对路径为当前目录路径（改动面非常大且易再次失效）。

### 3) 文档与内部链接更新
- 批量更新 `.trae/documents/*.md` 内的旧链接与文字：将旧目录名统一替换为当前目录名，避免误导。
- README 中的模型路径示例改为更通用写法（如 `/path/to/models/...` 或 `$PROJECT_DIR/../models/...` 形式），并与配置项命名保持一致。

### 4) 配置默认值去硬编码（增强可移植性）
- 调整 [app/core/config.py](file:///home/adt/QiGen/app/core/config.py#L4-L35) 里模型目录默认值：优先改为“无硬默认、必须通过环境变量设置”或改为相对路径策略（两者我会选更安全的‘必须显式配置’并在启动时给出清晰错误）。

### 5) 校验与自检（修改后执行）
- 运行一次静态校验：`python -m compileall`（确保语法无误）。
- 用 README 的启动方式起一次服务并访问 `/health`（确保项目名显示为 QiGen，且启动不依赖旧路径）。

## 交付结果
- 你会得到一套“目录改名后仍可用”的仓库：旧 `bm`/旧路径不再出现在关键配置中；开发环境按 README 可从零创建；仓库更干净可移植。
