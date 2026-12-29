"""SQLite owns document identity, file metadata and index publication decisions."""
import sqlite3
from contextlib import closing, contextmanager
from functools import lru_cache
from uuid import uuid4

from app.core.config import DATA_DIR
from app.core.exceptions import ServiceError
from app.core.timing import stage

DB_PATH = DATA_DIR / "managed" / "catalog.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(
    document_id TEXT PRIMARY KEY, latest_version_id TEXT NOT NULL, active_version_id TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, deleted_at TEXT
);
CREATE TABLE IF NOT EXISTS files(
    saved_filename TEXT PRIMARY KEY COLLATE NOCASE, document_id TEXT NOT NULL REFERENCES documents,
    original_filename TEXT, sha256 TEXT NOT NULL, file_size INTEGER NOT NULL,
    legacy INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS files_hash ON files(sha256);
CREATE TABLE IF NOT EXISTS aliases(
    saved_filename TEXT NOT NULL REFERENCES files, name TEXT NOT NULL,
    PRIMARY KEY(saved_filename, name)
);
CREATE TABLE IF NOT EXISTS versions(
    version_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents,
    saved_filename TEXT NOT NULL REFERENCES files,
    status TEXT NOT NULL CHECK(status IN ('uploaded','building','active','failed','retired')),
    strategy TEXT, chunk_size INTEGER, overlap INTEGER, model TEXT, dimensions INTEGER,
    chunk_count INTEGER, page_count INTEGER, char_count INTEGER, failure TEXT,
    cleanup TEXT NOT NULL DEFAULT 'none', cleanup_error TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS history ON versions(document_id);
CREATE UNIQUE INDEX IF NOT EXISTS one_active ON versions(document_id) WHERE status='active';
CREATE UNIQUE INDEX IF NOT EXISTS one_build ON versions(document_id) WHERE status='building';
"""
VERSION = """SELECT v.*, f.sha256,f.original_filename,f.file_size
             FROM versions v JOIN files f USING(saved_filename)"""
SUMMARY = """SELECT d.*,v.status,v.failure,v.saved_filename,
             (SELECT chunk_count FROM versions WHERE version_id=d.active_version_id) AS active_chunks,
             f.original_filename,f.sha256,f.file_size
             FROM documents d JOIN versions v ON v.version_id=d.latest_version_id
             JOIN files f ON f.saved_filename=v.saved_filename"""
CONFIG = ("strategy", "chunk_size", "overlap", "model", "dimensions")


@lru_cache(maxsize=32)
def _initialize(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db:
        db.executescript(SCHEMA)


@contextmanager
def transaction(write=False):
    try:
        _initialize(DB_PATH)
        with stage("sqlite"), closing(sqlite3.connect(DB_PATH, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            with db:
                yield db
    except sqlite3.Error as exc:
        raise ServiceError("DATABASE_ERROR") from exc


def _document(db, document_id, include_deleted=False):
    row = db.execute(SUMMARY + " WHERE d.document_id=?", (document_id,)).fetchone()
    if not row or (row["deleted_at"] and not include_deleted):
        raise ServiceError("DOCUMENT_NOT_FOUND")
    return dict(row)


def _version(db, version_id):
    return dict(db.execute(VERSION + " WHERE version_id=?", (version_id,)).fetchone())


def list_documents(include_deleted=False):
    where = "" if include_deleted else " WHERE d.deleted_at IS NULL"
    with transaction() as db:
        return [dict(r) for r in db.execute(SUMMARY + where + " ORDER BY d.rowid DESC")]


def detail(document_id, include_deleted=False):
    with transaction() as db:
        doc = _document(db, document_id, include_deleted)
        doc["versions"] = [dict(v) for v in db.execute(
            VERSION + " WHERE v.document_id=? ORDER BY v.rowid DESC", (document_id,))]
        doc["aliases"] = [dict(r) for r in db.execute(
            "SELECT saved_filename,name FROM aliases JOIN files USING(saved_filename) WHERE document_id=?",
            (document_id,))]
        return doc


def file_record(filename):
    if not DB_PATH.is_file():
        return None
    with transaction() as db:
        row = db.execute("""SELECT f.*,d.deleted_at,d.latest_version_id FROM files f
                            JOIN documents d USING(document_id) WHERE saved_filename=?""",
                         (filename,)).fetchone()
        return dict(row) if row else None


def _new_version(db, document_id, saved, vid):
    db.execute("UPDATE versions SET status='retired' WHERE document_id=? AND status='uploaded'",
               (document_id,))
    db.execute("INSERT INTO versions(version_id,document_id,saved_filename,status) VALUES(?,?,?,'uploaded')",
               (vid, document_id, saved))
    db.execute("UPDATE documents SET latest_version_id=? WHERE document_id=?", (vid, document_id))


def register(saved, name, digest, size, *, legacy=False, target=None, expected=None):
    """Serialize hash ownership across both published and pending content."""
    with transaction(write=True) as db:
        if legacy:
            existing = db.execute("SELECT document_id FROM files WHERE saved_filename=?", (saved,)).fetchone()
            if existing:
                doc = _document(db, existing["document_id"])
                return dict(document_id=doc["document_id"], version_id=doc["latest_version_id"],
                            saved_filename=doc["saved_filename"], deduplicated=True)
        if target:
            current = _document(db, target)
            if current["latest_version_id"] != expected or current["status"] == "building":
                raise ServiceError("VERSION_CONFLICT")
        owner = db.execute("""
            SELECT v.document_id,v.saved_filename,v.version_id,d.latest_version_id
            FROM files f JOIN versions v USING(saved_filename)
            JOIN documents d ON d.document_id=v.document_id
            WHERE f.sha256=? AND d.deleted_at IS NULL
              AND v.version_id IN (d.latest_version_id, d.active_version_id)
            ORDER BY v.version_id=d.latest_version_id DESC LIMIT 1""", (digest,)).fetchone()
        if owner and target and owner["document_id"] != target:
            raise ServiceError("DUPLICATE_DOCUMENT")
        if target and owner and owner["version_id"] != owner["latest_version_id"]:
            raise ServiceError("VERSION_CONFLICT")
        doc_id = owner["document_id"] if owner else target or uuid4().hex
        vid = owner["version_id"] if owner else uuid4().hex
        if not owner and not target:
            db.execute("INSERT INTO documents(document_id,latest_version_id) VALUES(?,?)", (doc_id, vid))
        if not owner or legacy:
            db.execute("""INSERT INTO files(saved_filename,document_id,original_filename,sha256,file_size,legacy)
                          VALUES(?,?,?,?,?,?)""", (saved, doc_id, name, digest, size, legacy))
        if not owner:
            _new_version(db, doc_id, saved, vid)
        canonical = owner["saved_filename"] if owner else saved
        if name:
            db.execute("INSERT OR IGNORE INTO aliases VALUES(?,?)", (canonical, name))
        return dict(document_id=doc_id, version_id=vid, saved_filename=canonical,
                    deduplicated=bool(owner))


def claim(doc_id, expected, config, *, retry=False):
    """Under the per-document lock, reuse the active build or reserve a fresh namespace."""
    with transaction(write=True) as db:
        doc = _document(db, doc_id)
        if doc["status"] == "building":
            raise ServiceError("VERSION_CONFLICT")
        if not retry and doc["active_version_id"]:
            active = _version(db, doc["active_version_id"])
            if (expected == active["version_id"] or
                    (doc["latest_version_id"] == expected and doc["sha256"] == active["sha256"])):
                if all(active[k] == config[k] for k in CONFIG):
                    return active
        if doc["latest_version_id"] != expected:
            raise ServiceError("VERSION_CONFLICT")
        v = _version(db, expected)
        if retry:
            if v["status"] != "failed":
                raise ServiceError("VERSION_CONFLICT")
            config = {key: v[key] for key in CONFIG}
        if v["status"] != "uploaded":
            expected = uuid4().hex
            _new_version(db, doc_id, v["saved_filename"], expected)
        db.execute("""UPDATE versions SET status='building',strategy=?,chunk_size=?,overlap=?,
                      model=?,dimensions=? WHERE version_id=?""",
                   (*[config[key] for key in CONFIG], expected))
        return _version(db, expected)


def publish(v, result):
    with transaction(write=True) as db:
        doc = _document(db, v["document_id"])
        if doc["latest_version_id"] != v["version_id"] or doc["status"] != "building":
            raise ServiceError("VERSION_CONFLICT")
        db.execute("UPDATE versions SET status='retired',cleanup='pending' WHERE version_id=?",
                   (doc["active_version_id"],))
        db.execute("""UPDATE versions SET status='active',chunk_count=?,page_count=?,char_count=?
                      WHERE version_id=?""",
                   (result["chunk_count"], result["page_count"], result["char_count"], v["version_id"]))
        db.execute("UPDATE documents SET active_version_id=? WHERE document_id=?",
                   (v["version_id"], v["document_id"]))


def fail(vid, reason, staged=True):
    with transaction(write=True) as db:
        db.execute("""UPDATE versions SET status='failed',failure=?,cleanup=?
                      WHERE version_id=? AND status='building'""",
                   (reason, "pending" if staged else "none", vid))


def tombstone(doc_id):
    with transaction(write=True) as db:
        _document(db, doc_id, include_deleted=True)
        db.execute("""UPDATE documents SET active_version_id=NULL,deleted_at=CURRENT_TIMESTAMP
                      WHERE document_id=? AND deleted_at IS NULL""", (doc_id,))
        db.execute("""UPDATE versions SET status='retired',
                      cleanup=CASE WHEN status='uploaded' THEN 'none' ELSE 'pending' END
                      WHERE document_id=? AND status IN ('active','building','uploaded')""", (doc_id,))


def cleanup_result(vid, error=None):
    with transaction(write=True) as db:
        db.execute("""UPDATE versions SET cleanup=?,cleanup_error=?
                      WHERE version_id=? AND status IN ('retired','failed')""",
                   ("failed" if error else "done", error, vid))


def recovery_ids():
    if not DB_PATH.is_file():
        return []
    with transaction() as db:
        return [r[0] for r in db.execute("""SELECT DISTINCT document_id FROM versions
              WHERE status='building' OR cleanup IN ('pending','failed')""")]


def active_chunk_counts():
    if not DB_PATH.is_file():
        return {}
    with transaction() as db:
        return dict(db.execute("""SELECT v.version_id,v.chunk_count FROM versions v
            JOIN documents d ON d.active_version_id=v.version_id
            WHERE v.status='active' AND d.deleted_at IS NULL"""))


def visibility():
    """Snapshot used as a pre-query allowlist and checked again after retrieval."""
    if not DB_PATH.is_file():
        return (), ()
    with transaction() as db:
        active = tuple(tuple(r) for r in db.execute("""
            SELECT v.model,v.dimensions,v.version_id FROM versions v
            JOIN documents d ON d.active_version_id=v.version_id
            WHERE v.status='active' AND d.deleted_at IS NULL ORDER BY v.version_id"""))
        hidden = tuple(r[0] for r in db.execute("""
            SELECT f.saved_filename FROM files f JOIN documents d USING(document_id)
            WHERE d.active_version_id IS NOT NULL OR d.deleted_at IS NOT NULL
            ORDER BY f.saved_filename"""))
        return active, hidden
