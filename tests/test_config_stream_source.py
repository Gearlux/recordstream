"""``ConfigStreamSource``: the records of a stream another config holds — its source alone, or with its ops."""

from pathlib import Path
from typing import Any, List, Tuple

import pytest
from confluid import configurable

from recordstream import RECORD_ID, IdentifiedSource, Stream
from recordstream.ops.derive import Derive
from recordstream.record_id import ROOT_VARS, has_record_keys, record_ids
from recordstream.sources import ConfigStreamSource
from recordstream.storage.derived import DerivedStore

CONFIG = """
train_set: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.range.RangeSource
    source: !class:recordstream.sources.files.FilesSource
      files: [a.png, b.png, c.png]
  ops:
    - !class:recordstream.ops.structure.RenameField {src: file, dst: path}
val_set: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.files.FilesSource
    files: [v.png]
small: !scope:size=small
  train_set: !class:recordstream.core.stream.Stream
    source: !class:recordstream.sources.files.FilesSource
      files: [only.png]
number: 3
"""


@pytest.fixture
def config(tmp_path: Path) -> Path:
    file = tmp_path / "train.yaml"
    file.write_text(CONFIG)
    return file


def test_it_builds_with_no_argument_and_loads_nothing() -> None:
    source = ConfigStreamSource()
    assert source._records is None
    with pytest.raises(ValueError, match="name the config"):
        len(source)


def test_by_default_it_reads_the_streams_source_without_its_ops(config: Path) -> None:
    source = ConfigStreamSource(config=str(config))
    records = list(source)
    assert [r["file"] for r in records] == ["a.png", "b.png", "c.png"]
    assert len(source) == 3 and source[1]["file"] == "b.png"


def test_apply_ops_reads_the_stream_as_the_config_defines_it(config: Path) -> None:
    records = list(ConfigStreamSource(config=str(config), apply_ops=True))
    assert [r["path"] for r in records] == ["a.png", "b.png", "c.png"]


def test_the_key_and_the_scopes_reach_the_config(config: Path) -> None:
    assert [r["file"] for r in ConfigStreamSource(config=str(config), key="val_set")] == ["v.png"]
    assert [r["file"] for r in ConfigStreamSource(config=str(config), scopes=["size=small"])] == ["only.png"]


def test_it_feeds_a_stream_of_its_own(config: Path) -> None:
    from recordstream.ops.structure import RenameField

    stream = Stream(ConfigStreamSource(config=str(config)), ops=[RenameField(src="file", dst="name")])
    assert [r["name"] for r in stream] == ["a.png", "b.png", "c.png"]


@pytest.mark.parametrize(
    "settings, said",
    [
        ({"key": "test_set"}, "holds no 'test_set' — it holds: train_set, val_set"),
        ({"key": "number"}, "not a stream with a source"),
    ],
)
def test_a_key_or_setting_it_cannot_read_is_refused_by_name(config: Path, settings: dict, said: str) -> None:
    with pytest.raises(ValueError, match=said):
        list(ConfigStreamSource(config=str(config), **settings))


PIECES = """
val_set: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.piece.PieceSource
    height: 8
    width: 8
    source: !class:recordstream.sources.files.FilesSource
      files: [whole.png, other.png]
"""


def test_a_dotted_key_reads_what_a_source_of_the_stream_is_made_from(tmp_path: Path) -> None:
    """A validation set of pieces: ``val_set.source`` is the source that cuts them, read for what IT reads — the whole
    pictures, whose records are never opened to say so."""
    (tmp_path / "train.yaml").write_text(PIECES)
    source = ConfigStreamSource(config=str(tmp_path / "train.yaml"), key="val_set.source")
    assert [record["file"] for record in source] == ["whole.png", "other.png"]


def test_a_dotted_key_that_leads_nowhere_names_what_is_there(tmp_path: Path) -> None:
    (tmp_path / "train.yaml").write_text(PIECES)
    with pytest.raises(ValueError, match=r"holds no 'val_set\.sauce' — its val_set holds: source"):
        len(ConfigStreamSource(config=str(tmp_path / "train.yaml"), key="val_set.sauce"))


#: A config whose top is a class, as a training run writes it (``config/final.yaml``): its streams are the class's
#: settings, beside a model.
RUN = """
_target_: {built}
name: trainer
model:
  _target_: {built}
  name: model
train_set: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.files.FilesSource
    files: [a.png, b.png]
val_set:
  _target_: recordstream.core.stream.Stream
  source:
    _target_: recordstream.sources.files.FilesSource
    files: [v.png]
"""

BUILT: List[str] = []


@configurable
class _Built:
    """A class of a training run's config — its trainer, its model: says when it is built."""

    def __init__(self, name: str = "", model: Any = None, train_set: Any = None, val_set: Any = None) -> None:
        BUILT.append(name)


class TestAConfigWhoseTopIsAClass:
    """The stream is read among the class's settings, and nothing but the stream is built — not the trainer, not
    its model."""

    @pytest.fixture
    def run(self, tmp_path: Path) -> Path:
        file = tmp_path / "final.yaml"
        file.write_text(RUN.format(built=f"{_Built.__module__}._Built"))
        BUILT.clear()
        return file

    def test_its_stream_is_read_and_nothing_else_is_built(self, run: Path) -> None:
        assert [r["file"] for r in ConfigStreamSource(config=str(run), key="val_set")] == ["v.png"]
        assert [r["file"] for r in ConfigStreamSource(config=str(run))] == ["a.png", "b.png"]
        assert BUILT == []

    def test_a_key_it_does_not_hold_is_refused_naming_the_classes_settings(self, run: Path) -> None:
        with pytest.raises(ValueError, match="holds no 'test_set' — it holds: name, model, train_set, val_set"):
            list(ConfigStreamSource(config=str(run), key="test_set"))


def test_a_config_it_cannot_read_declares_nothing(tmp_path: Path) -> None:
    assert ConfigStreamSource(config=str(tmp_path / "missing.yaml")).produces == {}


def test_it_is_a_source_of_the_palette() -> None:
    assert getattr(ConfigStreamSource, "__confluid_category__") == "source"


#: One training config, two folders of the same file names: ``train`` holds 10 in each file, ``val`` 200.
SPLITS = """
train_set: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.files.FilesSource
    root: {folder}/train
    pattern: "*.txt"
  ops:
    - !class:recordstream.ops.structure.RenameField {{src: file, dst: path}}
val_set: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.files.FilesSource
    root: {folder}/val
    pattern: "*.txt"
  ops:
    - !class:recordstream.ops.structure.RenameField {{src: file, dst: path}}
cut: !class:recordstream.core.stream.Stream
  source: !class:recordstream.sources.files.FilesSource
    root: {folder}/train
    pattern: "*.txt"
  ops:
    - !class:recordstream.ops.structure.BoxesToRecords {{boxes: target}}
"""


@configurable
class _Number:
    """Writes ``number``: what the record's file holds; counts its calls."""

    def __call__(self, record: Any) -> Any:
        CALLS.append(record[RECORD_ID])
        return {**record, "number": float(Path(record["file"]).read_text())}


CALLS: List[str] = []


@pytest.fixture
def splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ROOT_VARS:  # an id here is what the test's own folders give, not the machine's roots
        monkeypatch.delenv(name, raising=False)
    for split, number in (("train", "10"), ("val", "200")):
        (tmp_path / split).mkdir()
        for name in ("a.txt", "b.txt"):
            (tmp_path / split / name).write_text(number)
    config = tmp_path / "train.yaml"
    config.write_text(SPLITS.format(folder=tmp_path))
    CALLS.clear()
    return config


class TestItsRecordsAreNamedAsTheDatasetItReadsNamesThem:
    """A record of a config's dataset has the id the dataset gives it — never ``#0``, ``#1``, which every such
    source shares (measured before: ``val_set`` read ``train_set``'s kept rows, 10 where its files hold 200)."""

    def test_each_split_is_named_by_its_own_folder(self, splits: Path) -> None:
        folder = splits.parent.resolve()
        train = ConfigStreamSource(config=str(splits))
        val = ConfigStreamSource(config=str(splits), key="val_set")
        assert record_ids(train) == [f"{(folder / 'train').as_uri()}#a.txt", f"{(folder / 'train').as_uri()}#b.txt"]
        assert record_ids(val) == [f"{(folder / 'val').as_uri()}#a.txt", f"{(folder / 'val').as_uri()}#b.txt"]
        assert has_record_keys(train) and has_record_keys(val)

    def test_under_a_named_root_a_record_has_the_files_one_id(
        self, splits: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATA_ROOT", str(splits.parent))
        assert record_ids(ConfigStreamSource(config=str(splits), key="val_set")) == [
            "$DATA_ROOT#val/a.txt",
            "$DATA_ROOT#val/b.txt",
        ]

    def test_read_with_its_ops_each_record_is_the_record_of_the_source_it_was_made_from(self, splits: Path) -> None:
        val = ConfigStreamSource(config=str(splits), key="val_set", apply_ops=True)
        assert record_ids(val) == record_ids(ConfigStreamSource(config=str(splits), key="val_set"))
        assert has_record_keys(val)

    def test_ops_that_make_several_records_of_one_name_none_by_the_source(self, splits: Path) -> None:
        """A box's record is not its picture's: such a stream is read by walking it, and has no ids by place."""
        with pytest.raises(TypeError, match="ITERABLE-ONLY"):
            record_ids(ConfigStreamSource(config=str(splits), key="cut", apply_ops=True))

    def test_one_keeping_step_over_both_splits_answers_each_its_own(self, splits: Path) -> None:
        store = DerivedStore(root=str(splits.parent / "store"))

        def numbers(key: str) -> List[Tuple[str, float]]:
            stream = Stream(
                IdentifiedSource(source=ConfigStreamSource(config=str(splits), key=key)),
                ops=[Derive(ops=[_Number()], outputs=["number"], store=store)],
            )
            return [(Path(record[RECORD_ID]).name, record["number"]) for record in stream]

        assert numbers("train_set") == [("train#a.txt", 10.0), ("train#b.txt", 10.0)]
        assert numbers("val_set") == [("val#a.txt", 200.0), ("val#b.txt", 200.0)]
        assert len(CALLS) == 4, "no record read another's kept row"
