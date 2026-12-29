from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    version_id: str
    deduplicated: bool
    filename: str = Field(description="上传时的文件名")
    saved_filename: str = Field(description="后续接口使用的 UUID 文件名")
    file_size: int = Field(description="文件字节数")
    status: str = Field(description="上传状态")


class DocumentInfo(BaseModel):
    filename: str = Field(description="保存后的文件名")
    page_count: int | None = Field(description="PDF 页数，TXT 为 null")
    char_count: int = Field(description="解析文本字符数")


class ParseResponse(DocumentInfo):
    text: str = Field(description="前 5000 个字符")


class ChunkLocation(BaseModel):
    document_id: str | None = None
    version_id: str | None = None
    source: str = Field(description="兼容旧记录的来源标识")
    chunk_index: int = Field(description="从 0 开始的块序号")
    original_filename: str | None = Field(None, description="上传原名，未知时为空")
    saved_filename: str | None = Field(None, description="实际存储文件名")
    offset_reference: str | None = Field(None, description="parsed_text 为解析全文，旧记录可能未知")
    start_char: int | None = Field(None, description="从 0 开始的字符位置，包含")
    end_char: int | None = Field(None, description="字符结束位置，不包含")
    start_page: int | None = Field(None, description="首个非空白字符所在 PDF 页，从 1 开始")
    end_page: int | None = Field(None, description="末个非空白字符所在 PDF 页，包含")
    chunk_strategy: str | None = None
    chunk_size: int | None = None
    overlap: int | None = None


class Chunk(ChunkLocation):
    start_char: int = Field(description="起始位置，包含")
    end_char: int = Field(description="结束位置，不包含")
    text: str = Field(description="块内容")


class ProcessResponse(DocumentInfo):
    chunk_count: int = Field(description="总块数")
    chunks: list[Chunk] = Field(description="最多预览前 10 块")


class IndexResponse(DocumentInfo):
    document_id: str
    version_id: str
    reused: bool
    chunk_count: int = Field(description="总块数")
    stored_count: int = Field(description="本次提交的块数，含更新")
    collection_name: str = Field(description="目标集合")
    status: str = Field(description="入库状态")
