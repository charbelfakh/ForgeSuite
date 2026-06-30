"""Resolve Source Image node config to a BGR numpy array."""

from core.pipeline.source_image import (  # noqa: F401
    SOURCE_MODES,
    advance_folder_source_index,
    auto_run_image_indices,
    folder_image_count,
    list_folder_images,
    load_source_from_config,
    resolve_source_mode,
    source_summary,
)
