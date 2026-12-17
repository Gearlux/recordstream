"""
RecordStream: Modular, functional data pipelines.

The data model is the RECORD: a record is a plain ``dict`` of typed values (each value
owning its metadata — an ``Image`` its layout, a ``Label`` its classes), and ops dispatch
on value TYPE (the torchvision-v2 model). Bare albumentations / torchvision ``transforms.v2``
transforms drop into any ops list AS-IS — the engine invokes each op family natively
(``recordstream.core.families._apply_op``). Import the whole surface from the package top level
(``from recordstream import Record, Image, Transform, Pipeline, ...``).
"""

# --- shared infrastructure -----------------------------------------------------------------
from importlib.metadata import PackageNotFoundError, version

from recordstream.algorithm import Algorithm, AlgorithmSlot, AlgorithmSpec, algorithm_spec, returns
from recordstream.batch import (
    batch_boxes,
    batch_metadata,
    batch_tensor,
    batch_values,
    multi_hot,
    per_record_predictions,
)
from recordstream.collate import (
    collate,
    collate_list,
    collate_records,
    get_collate,
    register_collate,
    registered_collates,
)
from recordstream.core import (
    FilterOp,
    JointStream,
    RecordSource,
    Stream,
    WrappedOp,
    ensure_materialized,
    ensure_record_dataset,
    prepare_record_dataset,
    register_op_family,
    registered_op_families,
)

# --- the record data model + transforms + item codec ----------------------------------------
from recordstream.describe import DatasetSpec, DescribeError, Field, default_picture, describe, describe_record
from recordstream.dispatch import dispatch, register_kernel, registered_kernels
from recordstream.exceptions import RecordstreamError
from recordstream.flow import FlowGraph
from recordstream.formats import (
    FORMAT_GROUP,
    FileFormat,
    ScansFiles,
    WritesAnnotations,
    WritesFiles,
    file_formats,
    sibling,
)
from recordstream.io import (
    EncodedField,
    EncodedItem,
    decode_item,
    decode_record,
    encode_item,
    encode_record,
    register_io,
)
from recordstream.items import (
    Boxes,
    Embedding,
    FeatureMap,
    Image,
    Label,
    Logits,
    Mask,
    MultiLabel,
    NDArrayItem,
    Probabilities,
    Record,
    get_item_type,
    is_class_id,
    is_item,
    item_data,
    item_type_names,
    item_types,
    item_value,
    register_item,
    resolve_entry,
    resolve_item,
    with_data,
)
from recordstream.labels import LabelMap, class_counts, inverse_frequency_weights
from recordstream.outputs import (
    ClassificationOutput,
    DetectionOutput,
    DetectionPredictions,
    RestorationOutput,
    SegmentationOutput,
    classification_output,
    restoration_output,
    segmentation_output,
)
from recordstream.parts import PartError, Parts, part_graph, part_records, parts_of
from recordstream.payloads import (
    Axis,
    Overlay,
    PayloadError,
    Raster,
    Scatter,
    Series,
    Table,
    payload_from_json,
    payload_json,
)
from recordstream.predictions import ClassificationPredictionsSink, PredictionsSink
from recordstream.processing import DatasetProcessor
from recordstream.projection import (
    SupportsProjection,
    class_names,
    first_value,
    iter_key,
    num_classes,
    num_mask_classes,
    project,
)
from recordstream.record_id import (
    LINEAGE,
    MADE_FROM,
    PARENT_ID,
    RECORD_ID,
    Lineage,
    LineageStep,
    MadeFrom,
    NoSuchRecord,
    SupportsRecordKeys,
    box_of,
    box_region,
    declare_origin,
    declared_lineage,
    derive,
    derived_id,
    has_record_keys,
    lineage_of,
    listed_root,
    read_record,
    record_ids,
    split_box_region,
    whole_ids,
)
from recordstream.runnable import (
    ProgressCallback,
    ProgressReporting,
    RunnableTask,
    TorchRunner,
    entrypoint,
    entrypoint_tasks,
    run_entrypoint,
    runnable_entrypoints,
)
from recordstream.sources import (
    ConcatSource,
    DatasetSplit,
    DrawSource,
    HuggingFaceSource,
    IdentifiedSource,
    RangeSource,
    SplitName,
)
from recordstream.summaries import BoxSizes, ClassCounts, Histogram, Summary, SummaryError, summaries_for
from recordstream.transform import (
    ExpandTransform,
    FilterTransform,
    FunctionTransform,
    JoinTransform,
    Pipeline,
    Transform,
    as_transform,
)
from recordstream.uri import SupportsDatasetIdentity, dataset_uri, dataset_uris, dataset_url
from recordstream.views import HeldPicture, ImageView, View, ViewError, views_for
from recordstream.workflow import AllOf, AnyOf, Conditional, Not, PathExists, Sequence, Switch

try:
    # Single source of truth: the installed distribution's metadata, i.e. pyproject.toml's
    # `version` (the distribution is `recordstream`). Never type the number in here as well.
    __version__ = version("recordstream")
except PackageNotFoundError:  # pragma: no cover - uninstalled source checkout
    __version__ = "0.0.0.dev0"

__all__ = [
    # ---- the root of every error recordstream raises ----
    "RecordstreamError",
    # ---- record data model ----
    "Record",
    "NDArrayItem",
    "Image",
    "Mask",
    "Embedding",
    "FeatureMap",
    "Logits",
    "Probabilities",
    "Boxes",
    "Label",
    "MultiLabel",
    "is_class_id",
    "register_item",
    "item_types",
    "item_type_names",
    "get_item_type",
    "is_item",
    "item_data",
    "item_value",
    "resolve_entry",
    "resolve_item",
    "with_data",
    "Transform",
    "FilterTransform",
    "ExpandTransform",
    "JoinTransform",
    "Pipeline",
    "FunctionTransform",
    "as_transform",
    # ---- algorithms: declared params / inputs / outputs, the op derived ----
    "Algorithm",
    "AlgorithmSlot",
    "AlgorithmSpec",
    "algorithm_spec",
    "returns",
    "dispatch",
    "register_kernel",
    "registered_kernels",
    "EncodedItem",
    "EncodedField",
    "register_io",
    "encode_item",
    "decode_item",
    "encode_record",
    "decode_record",
    # ---- shared infrastructure ----
    "Stream",
    "JointStream",
    "RecordSource",
    "ensure_materialized",
    "ensure_record_dataset",
    "prepare_record_dataset",
    "FilterOp",
    "WrappedOp",
    "register_op_family",
    "registered_op_families",
    "FlowGraph",
    "collate",
    "batch_metadata",
    "batch_boxes",
    "batch_tensor",
    "batch_values",
    "multi_hot",
    "per_record_predictions",
    "collate_list",
    "collate_records",
    "get_collate",
    "register_collate",
    "registered_collates",
    "LabelMap",
    "class_counts",
    "inverse_frequency_weights",
    # ---- prediction contracts + sinks ----
    "ClassificationOutput",
    "DetectionOutput",
    "DetectionPredictions",
    "RestorationOutput",
    "SegmentationOutput",
    "classification_output",
    "restoration_output",
    "segmentation_output",
    "PredictionsSink",
    "ClassificationPredictionsSink",
    # ---- sources ----
    "HuggingFaceSource",
    "DatasetSplit",
    "RangeSource",
    "ConcatSource",
    "DrawSource",
    "SplitName",
    # ---- file formats ----
    "FORMAT_GROUP",
    "FileFormat",
    "ScansFiles",
    "WritesAnnotations",
    "WritesFiles",
    "file_formats",
    "sibling",
    # ---- dataset identity ----
    "SupportsDatasetIdentity",
    "dataset_uri",
    "dataset_uris",
    "dataset_url",
    # ---- record identity ----
    "LINEAGE",
    "MADE_FROM",
    "PARENT_ID",
    "RECORD_ID",
    "IdentifiedSource",
    "Lineage",
    "LineageStep",
    "MadeFrom",
    "NoSuchRecord",
    "SupportsRecordKeys",
    "box_of",
    "box_region",
    "derive",
    "derived_id",
    "has_record_keys",
    "declare_origin",
    "declared_lineage",
    "lineage_of",
    "listed_root",
    "read_record",
    "record_ids",
    "split_box_region",
    "whole_ids",
    # ---- the parts of a record, made by the graph their set's type names ----
    "PartError",
    "Parts",
    "part_graph",
    "part_records",
    "parts_of",
    # ---- describing a dataset and a record, and drawing a record as a payload ----
    "DatasetSpec",
    "DescribeError",
    "Field",
    "default_picture",
    "describe",
    "describe_record",
    "Axis",
    "Overlay",
    "Raster",
    "HeldPicture",
    "ImageView",
    "View",
    "ViewError",
    "views_for",
    "PayloadError",
    "Scatter",
    "Series",
    "Table",
    "payload_from_json",
    "payload_json",
    "BoxSizes",
    "ClassCounts",
    "Histogram",
    "Summary",
    "SummaryError",
    "summaries_for",
    # ---- projection ----
    "SupportsProjection",
    "first_value",
    "iter_key",
    "class_names",
    "num_classes",
    "num_mask_classes",
    "project",
    # ---- runnable protocol + orchestration ----
    "TorchRunner",
    "ProgressReporting",
    "ProgressCallback",
    "RunnableTask",
    "entrypoint",
    "entrypoint_tasks",
    "run_entrypoint",
    "runnable_entrypoints",
    "DatasetProcessor",
    "Sequence",
    "Conditional",
    "Switch",
    "PathExists",
    "Not",
    "AllOf",
    "AnyOf",
]
