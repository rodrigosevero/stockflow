"""Snapshot consistente do banco operacional via API de backup do SQLite."""

from __future__ import annotations

import hashlib
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from api import database
from src import config

BACKUP_DIR = config.ROOT_DIR / "backups"
TABLES = ("predictions", "market_history", "update_runs")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_target(directory: Path, stamp: str) -> Path:
    candidate = directory / f"stockflow_{stamp}.db"
    if not candidate.exists():
        return candidate
    for index in range(1, 1000):
        candidate = directory / f"stockflow_{stamp}_{index}.db"
        if not candidate.exists():
            return candidate
    raise RuntimeError("Não foi possível gerar nome único de backup")


def _ro_connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def run(source=None, backup_dir=None) -> dict:
    source_path = Path(source) if source else database.db_path()
    if not source_path.exists():
        raise FileNotFoundError(f"Banco operacional não encontrado: {source_path}")
    target_dir = Path(backup_dir) if backup_dir else BACKUP_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(ZoneInfo(config.TIMEZONE)).strftime("%Y%m%d_%H%M%S")
    target = _unique_target(target_dir, stamp)

    src_conn = _ro_connect(source_path)
    dst_conn = sqlite3.connect(target)
    try:
        src_conn.backup(dst_conn)
        # Snapshot autocontido: evita herdar WAL e criar arquivos -wal/-shm
        dst_conn.execute("PRAGMA journal_mode=DELETE")
        dst_conn.commit()
    finally:
        dst_conn.close()
        src_conn.close()

    check = _ro_connect(target)
    try:
        integrity = str(check.execute("PRAGMA integrity_check").fetchone()[0])
        if integrity.lower() != "ok":
            check.close()
            target.unlink(missing_ok=True)
            raise RuntimeError(f"integrity_check falhou: {integrity}")
        existing = {
            row[0]
            for row in check.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        counts = {
            table: (
                int(check.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                if table in existing
                else 0
            )
            for table in TABLES
        }
    finally:
        check.close()

    return {
        "path": str(target),
        "size_bytes": target.stat().st_size,
        "sha256": _sha256(target),
        "integrity": integrity,
        "counts": counts,
    }


def main() -> None:
    result = run()
    print(f"[ok] backup: {result['path']}")
    print(f"     tamanho: {result['size_bytes']} bytes")
    print(f"     sha256: {result['sha256']}")
    print(f"     integrity_check: {result['integrity']}")
    print(
        "     registros: "
        + ", ".join(f"{k}={v}" for k, v in result["counts"].items())
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[erro] {exc}", file=sys.stderr)
        sys.exit(1)
