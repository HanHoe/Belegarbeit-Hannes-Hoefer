"""Dataset loading and reproducible split helpers."""

from .annotation_loader import (
    ACTIVE_LABELS,
    AnnotationLoader,
    load_dataset,
    load_feature_dataset,
    validate_feature_matrix,
)
from .data_quality_audit import audit_feature_quality, write_quality_audit
from .provenance import (
	SOURCE_GROUP_COLUMN,
	add_source_group,
	derive_source_group,
	summarize_source_groups,
	write_source_group_report,
)

_SPLITTER_EXPORTS = {
	"load_splits",
	"regenerate_splits",
	"save_splits",
	"stratified_split",
	"grouped_stratified_split",
	"validate_group_disjointness",
	"validate_feature_column_order",
	"validate_video_path_disjointness",
}


def __getattr__(name: str):
	"""Load split helpers lazily so ``python -m`` emits no import warning."""
	if name not in _SPLITTER_EXPORTS:
		raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
	from . import data_splitter

	value = getattr(data_splitter, name)
	globals()[name] = value
	return value

__all__ = [
	"ACTIVE_LABELS",
	"AnnotationLoader",
	"audit_feature_quality",
	"SOURCE_GROUP_COLUMN",
	"add_source_group",
	"derive_source_group",
	"load_dataset",
	"load_feature_dataset",
	"validate_feature_matrix",
	"write_quality_audit",
	"summarize_source_groups",
	"write_source_group_report",
	"load_splits",
	"regenerate_splits",
	"save_splits",
	"stratified_split",
	"grouped_stratified_split",
	"validate_group_disjointness",
	"validate_feature_column_order",
	"validate_video_path_disjointness",
]
