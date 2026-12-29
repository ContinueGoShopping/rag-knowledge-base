import hashlib
import logging
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import DATA_DIR
from app.api.errors import error_models
from app.core.exceptions import ServiceError
from app.schemas.document import IndexResponse, ParseResponse, ProcessResponse, UploadResponse
from app.services import catalog, document_lifecycle as lifecycle
from app.services.document_parser import parse_document
from app.services.chunker import ChunkLimitError, DEFAULT_OVERLAP, DEFAULT_SIZE, Strategy, validate_options
from app.services.document_processor import process_document

router = APIRouter(prefix="/documents", tags=["文档"], responses=error_models(400, 404, 409, 413, 422, 500))
UPLOAD_DIR = DATA_DIR / "uploads"
MAX_FILE_SIZE = 10 * 1024 * 1024


def chunk_options(strategy: Strategy = "fixed", chunk_size: int = DEFAULT_SIZE,
                  overlap: int = DEFAULT_OVERLAP) -> dict:
    try:
        validate_options(strategy, chunk_size, overlap)
    except ChunkLimitError:
        raise
    except ValueError as exc:
        raise ServiceError("INVALID_REQUEST") from exc
    return dict(strategy=strategy, chunk_size=chunk_size, overlap=overlap)


def checked_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise ServiceError("UNSUPPORTED_FORMAT")
    return suffix


def get_uploaded_file_path(filename: str) -> Path:
    # 同时拒绝 Windows 设备名、备用数据流和两种路径分隔符。
    if (not filename or len(filename) > 255 or PureWindowsPath(filename).is_reserved()
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in filename)):
        raise ServiceError("INVALID_FILENAME")
    checked_suffix(filename)
    path = UPLOAD_DIR / filename
    if path.is_symlink() or path.resolve().parent != UPLOAD_DIR.resolve():
        raise ServiceError("INVALID_FILENAME")
    if not path.is_file():
        raise ServiceError("DOCUMENT_NOT_FOUND")
    record = catalog.file_record(filename)
    if record and record["deleted_at"]:
        raise ServiceError("DOCUMENT_NOT_FOUND")
    return path


async def _store(file: UploadFile, target=None, expected=None):
    filename = PureWindowsPath(file.filename or "").name
    saved = uuid4().hex + checked_suffix(filename)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / saved
    size = 0
    digest = hashlib.sha256()
    # 排他创建成功后才负责清理，避免误删已有文件。
    output = path.open("xb")
    completed = False
    try:
        with output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_FILE_SIZE:
                    raise ServiceError("FILE_TOO_LARGE")
                digest.update(chunk)
                await run_in_threadpool(output.write, chunk)
        registered = await run_in_threadpool(catalog.register, saved, filename, digest.hexdigest(),
                                             size, target=target, expected=expected)
        completed = not registered["deduplicated"]
    finally:
        if not completed:
            path.unlink(missing_ok=True)
    return UploadResponse(filename=filename, file_size=size, status="uploaded", **registered)


@router.post("/upload", response_model=UploadResponse, summary="上传 PDF 或 TXT")
async def upload_document(file: UploadFile = File(description="最大 10 MB")):
    return await _store(file)


@router.post("/parse/{filename}", response_model=ParseResponse, summary="解析 saved_filename 并预览文本")
def parse_uploaded_document(filename: str):
    result = parse_document(get_uploaded_file_path(filename))
    result["text"] = result["text"][:5000]
    return result


@router.post("/process/{filename}", response_model=ProcessResponse, summary="预览 saved_filename 的分块")
def process_uploaded_document(filename: str, options: dict = Depends(chunk_options)):
    path = get_uploaded_file_path(filename)
    result = process_document(path, **options, file_info=catalog.file_record(filename))
    result["chunks"] = result["chunks"][:10]
    return result


@router.post("/index/{filename}", response_model=IndexResponse, responses=error_models(502, 504),
             summary="将 saved_filename 向量化并入库")
def index_uploaded_document(filename: str, request: Request, options: dict = Depends(chunk_options)):
    doc = lifecycle.register_legacy(get_uploaded_file_path(filename))
    stored = lifecycle.build(UPLOAD_DIR, doc["document_id"], doc["version_id"], options)
    logging.getLogger("rag").info("request_id=%s stored_count=%d", request.state.request_id, stored["stored_count"])
    return stored


@router.get("", summary="文档列表")
def documents(include_deleted: bool = False):
    return catalog.list_documents(include_deleted)


@router.get("/{document_id}", summary="文档、版本及清理状态")
def document_detail(document_id: str, include_deleted: bool = False):
    return catalog.detail(document_id, include_deleted)


@router.put("/{document_id}", response_model=IndexResponse, responses=error_models(502, 504),
            summary="上传替换文件并构建版本")
async def update_document(document_id: str, file: UploadFile = File(), options: dict = Depends(chunk_options)):
    doc = await run_in_threadpool(catalog.detail, document_id)
    uploaded = await _store(file, document_id, doc["latest_version_id"])
    return await run_in_threadpool(lifecycle.build, UPLOAD_DIR, document_id, uploaded.version_id, options)


@router.post("/{document_id}/reindex", response_model=IndexResponse, responses=error_models(502, 504))
def reindex(document_id: str, options: dict = Depends(chunk_options)):
    doc = catalog.detail(document_id)
    return lifecycle.build(UPLOAD_DIR, document_id, doc["latest_version_id"], options)


@router.post("/{document_id}/retry", response_model=IndexResponse, responses=error_models(502, 504))
def retry(document_id: str):
    doc = catalog.detail(document_id)
    return lifecycle.build(UPLOAD_DIR, document_id, doc["latest_version_id"], {}, retry=True)


@router.delete("/{document_id}", summary="撤销可见性并尝试回收向量")
def delete_document(document_id: str):
    return lifecycle.delete(document_id)


@router.post("/{document_id}/cleanup", summary="重试未完成的索引清理")
def cleanup(document_id: str):
    return lifecycle.cleanup(document_id)
