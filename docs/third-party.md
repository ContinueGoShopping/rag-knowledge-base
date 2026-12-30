# 第三方依赖、模型与素材许可

[项目首页](../README.md) · [运行手册](operations.md)

以下为直接依赖的许可核查记录，依据 Python 3.12 环境实际安装的发行包元数据、随包 LICENSE 及上游项目。版本以[后端](../requirements.txt)、[界面](../requirements-ui.txt)和[评测](../requirements-evaluation.txt)声明为准。本项目尚未指定整体开源许可证。

| 组件 | 许可与核查入口 |
| --- | --- |
| PDF 解析 | [PyMuPDF 2.2](https://pypi.org/project/PyMuPDF/2.2/) 的发行信息列出 GNU AGPL 3.0 或 Artifex 商业许可，见[上游许可](https://github.com/pymupdf/PyMuPDF#license-and-copyright) |
| 应用、配置与工具 | [FastAPI](https://github.com/fastapi/fastapi)、[Pydantic](https://github.com/pydantic/pydantic)、[filelock](https://github.com/tox-dev/filelock)、[jieba](https://github.com/fxsjy/jieba)、[openpyxl](https://pypi.org/project/openpyxl/3.1.5/)、[zai-sdk](https://pypi.org/project/zai-sdk/0.2.3/) 为 MIT。zai-sdk 以包内 LICENSE 为据 |
| 服务与客户端 | [Uvicorn](https://github.com/encode/uvicorn)、[Starlette](https://github.com/encode/starlette)、[HTTPX](https://github.com/encode/httpx)、[python-dotenv](https://github.com/theskumar/python-dotenv)、[psutil](https://github.com/giampaolo/psutil) 为 BSD-3-Clause |
| 存储、界面、分词与表单 | [Chroma](https://github.com/chroma-core/chroma)、[Streamlit](https://github.com/streamlit/streamlit)、[Hugging Face Tokenizers 1.0.0](https://github.com/huggingface/tokenizers/blob/v1.0.0/LICENSE)、[python-multipart](https://github.com/Kludex/python-multipart) 为 Apache-2.0 |
| 数值与推理 | [ONNX Runtime](https://github.com/microsoft/onnxruntime) 为 MIT。[NumPy](https://github.com/numpy/numpy) 2.5.5 的发行元数据列出 BSD-3-Clause、0BSD、MIT、Zlib、CC0-1.0，另需保留所用平台二进制发行包附带的第三方声明 |
| 可选重排模型 | [cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 模型卡](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) 标为 Apache-2.0。仓库只提供准备方式及[冻结修订与摘要](evaluation_parameters.json)，不分发模型文件 |

## PDF 解析与项目许可选择

[PDF 解析器](../app/services/document_parser.py)直接调用 PyMuPDF。2.2 发行包的 `COPYING` 列出 GNU AGPL v3 和 Artifex 商业许可。安装时引入的 [pymupdf-layout 2.2](https://pypi.org/project/pymupdf-layout/2.2/) 和 [pymupdf4llm 2.2](https://pypi.org/project/pymupdf4llm/2.2/) 均为解决升级兼容问题的空包。两者原有的功能代码已合入 PyMuPDF 2.x。

保留现有 PDF 集成时，AGPL-3.0 是可评估的开源方案。作者应先确认有权授权项目代码及贡献，逐项核对第三方条款，并明确语料、截图等素材的授权范围。若选择该方案，需按[许可全文](https://spdx.org/licenses/AGPL-3.0-only.html)和实际交付方式处理以下事项。

- **分发源码**时附许可证全文，保留适用的版权、许可和免责声明。分发受许可约束的修改版时，注明修改及日期，并按第 5 条处理整个受覆盖作品的授权。
- **分发二进制或镜像**时按第 6 条提供相应版本的完整对应源码，包括所需的构建和安装脚本。
- **提供网络服务**时，若修改后的受覆盖程序支持远程交互，按第 13 条向所有远程交互用户显著提供免费获取该版本对应源码的途径。

若对集成范围、网络部署或履行上述条件有疑问，应在发布前向权利方确认，或评估 [Artifex 商业许可](https://artifex.com/licensing/)。本页仅记录依赖与许可选项，不授予项目整体许可。

## 模型、界面和示例资料

- **重排模型**使用[固定修订的 INT8 权重](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/blob/1427fd652930e4ba29e8149678df786c240d8825/onnx/model_quint8_avx2.onnx)，由使用者[自行下载并校验](operations.md#model)。若再分发，按 [Apache-2.0 第 4 条](https://www.apache.org/licenses/LICENSE-2.0)附许可、保留适用声明及上游 NOTICE 中的相关归属信息，并标明修改过的文件。
- **字体与图标**方面，[样式表](../ui/theme.css)按本机可用字体选择 Microsoft YaHei UI、PingFang SC、Noto Sans SC 或通用无衬线字体。仓库未附字体文件。Streamlit 控件使用 [Google Material Symbols](https://developers.google.com/fonts/docs/material_symbols)（Apache-2.0）。[界面辅助模块](../ui/common.py)另有内嵌 SVG 路径，其创作来源及可能的署名要求待作者确认。
- **语料与截图**包括[模拟企业文档](../evaluation/datasets/v2/corpus)、AI 生成与辅助复核的[问题和参考标注](evaluation_report.md)，以及[实时服务和历史回放截图](images)。实时问答截图含在线模型输出。作者需确认语料、截图内素材及生成内容的公开展示与再分发权限。

智谱 SDK 的代码许可不授予模型服务、生成内容或数据的使用权。使用在线服务前，需另行核对账户条款、计费和文档外发授权。此清单不覆盖全部间接依赖、操作系统组件及镜像内二进制文件。再分发时应针对实际构建产物收集许可证和 NOTICE。
