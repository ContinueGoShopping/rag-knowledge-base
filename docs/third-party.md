# 第三方依赖和模型许可

[项目首页](../README.md) · [运行手册](operations.md)

以下为直接依赖的许可核查记录，依据 Python 3.12 环境实际安装的发行包元数据、随包 LICENSE 及上游项目。版本以[后端](../requirements.txt)、[界面](../requirements-ui.txt)和[评测](../requirements-evaluation.txt)声明为准。本项目尚未指定整体开源许可证。

| 组件 | 许可与核查入口 |
| --- | --- |
| PDF 解析 | [PyMuPDF 2.2](https://pypi.org/project/PyMuPDF/2.2/) 的发行信息列出 GNU AGPL 3.0 或 Artifex 商业许可，见[上游许可](https://github.com/pymupdf/PyMuPDF#license-and-copyright) |
| 应用、配置与工具 | [FastAPI](https://github.com/fastapi/fastapi)、[Pydantic](https://github.com/pydantic/pydantic)、[filelock](https://github.com/tox-dev/filelock)、[jieba](https://github.com/fxsjy/jieba)、[openpyxl](https://pypi.org/project/openpyxl/3.1.5/)、[zai-sdk](https://pypi.org/project/zai-sdk/0.2.3/) 为 MIT。zai-sdk 以包内 LICENSE 为据 |
| 服务与客户端 | [Uvicorn](https://github.com/encode/uvicorn)、[Starlette](https://github.com/encode/starlette)、[HTTPX](https://github.com/encode/httpx)、[python-dotenv](https://github.com/theskumar/python-dotenv)、[psutil](https://github.com/giampaolo/psutil) 为 BSD-3-Clause |
| 存储、界面、分词与表单 | [Chroma](https://github.com/chroma-core/chroma)、[Streamlit](https://github.com/streamlit/streamlit)、[Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)、[python-multipart](https://github.com/Kludex/python-multipart) 为 Apache-2.0。Tokenizers 以上游仓库声明为据 |
| 数值与推理 | [ONNX Runtime](https://github.com/microsoft/onnxruntime) 为 MIT。[NumPy](https://github.com/numpy/numpy) 2.5.5 的发行元数据列出 BSD-3-Clause、0BSD、MIT、Zlib、CC0-1.0，另需保留所用平台二进制发行包附带的第三方声明 |
| 可选重排模型 | [cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 模型卡](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) 标为 Apache-2.0。仓库只提供准备方式及[冻结修订与摘要](evaluation_parameters.json)，不分发模型文件 |

**发布前需要单独处理 PyMuPDF 的许可选择。** 在公开分发源码、打包镜像或提供网络服务前，结合实际使用和发布方式核对 [AGPL 原文](https://www.gnu.org/licenses/agpl-3.0.html) 与 [Artifex 的许可选项](https://artifex.com/licensing/)。不要将其他依赖的宽松许可证直接套用到整个工程。

智谱 SDK 的代码许可不授予模型服务、生成内容或数据的使用权。使用在线服务前，需另行核对账户条款、计费和文档外发授权。此清单不覆盖全部间接依赖、操作系统组件及镜像内二进制文件。再分发时应针对实际构建产物收集许可证和 NOTICE。
