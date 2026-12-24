from typing import Any


def get_runtime_config(key: str, default: Any) -> Any:
    """Read a runtime knob from PostgreSQL RuntimeConfig, falling back to default."""
    try:
        from chitrapat.models import RuntimeConfig

        row = RuntimeConfig.objects.filter(key=key).first()
        if row is not None and row.value is not None:
            return row.value
    except Exception:
        pass
    return default
