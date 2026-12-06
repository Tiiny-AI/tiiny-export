"""Common utilities, configurations, and pipeline infrastructure for tiiny_export."""

import logging
from typing import Optional


# ---------------------------------------------------------------------------
# Version checking (existing)
# ---------------------------------------------------------------------------


def _normalize_version_input(raw: Optional[str | int | float]) -> Optional[str]:
    if raw is None:
        return None
    value = str(raw).strip()
    return value or None


def check_transformers_lib_version(
    require_min: Optional[str | int | float] = None,
    require_max: Optional[str | int | float] = None,
) -> bool:
    """
    Check if the installed transformers library version is within the specified range.

    Args:
        require_min (Optional[str | int | float]): Minimum required version (inclusive).
        require_max (Optional[str | int | float]): Maximum required version (inclusive).

    Returns:
        bool: True if the installed version is within the specified range, False otherwise.
    """
    import transformers
    from packaging import version

    logger = logging.getLogger(__name__)
    require_min_str = _normalize_version_input(require_min)
    require_max_str = _normalize_version_input(require_max)

    if require_min_str is None and require_max_str is None:
        return True

    installed_version = version.parse(transformers.__version__)
    logger.info(f"Installed transformers version: {installed_version}")

    if require_min_str is not None and installed_version < version.parse(require_min_str):
        logger.warning(
            "Installed transformers version %s is lower than the required minimum %s",
            installed_version,
            require_min_str,
        )
        return False

    if require_max_str is not None and installed_version > version.parse(require_max_str):
        logger.warning(
            "Installed transformers version %s is higher than the required maximum %s",
            installed_version,
            require_max_str,
        )
        return False

    return True


# ---------------------------------------------------------------------------
# Re-export common pipeline infrastructure (Phase 1 refactor)
# ---------------------------------------------------------------------------

from tiiny_export.exporters.common.component_pipeline import (  # noqa: E402, F401
    BaseComponentPipelineExporter,
)
from tiiny_export.exporters.common.component_spec import (  # noqa: E402, F401
    ArtifactRegistry,
    AssetSpec,
    BucketSpec,
    ComponentSpec,
)
