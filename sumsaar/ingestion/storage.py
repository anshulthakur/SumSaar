import gzip
import json
import os
from pathlib import Path
from typing import Protocol


class StorageBackend(Protocol):
    """Pluggable cold-storage interface for archived RawArticle payloads."""

    def save_json(self, key: str, payload: dict) -> str:
        ...

    def load_json(self, uri: str) -> dict:
        ...


class LocalCompressedStorage:
    """Stores gzipped JSON payloads on a mounted local/Docker volume."""

    def __init__(self, base_dir: str | None = None):
        self.base_dir = Path(
            base_dir or os.getenv('ARCHIVE_DIR', '/app/sumsaar/runtime/archives')
        )

    def save_json(self, key: str, payload: dict) -> str:
        target = self.base_dir / f'{key}.json.gz'
        target.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(target, 'wt', encoding='utf-8') as gz:
            json.dump(payload, gz)
        return str(target)

    def load_json(self, uri: str) -> dict:
        path = Path(uri)
        if not path.exists():
            return {}
        with gzip.open(path, 'rt', encoding='utf-8') as gz:
            return json.load(gz)


def get_storage_backend() -> StorageBackend:
    return LocalCompressedStorage()
