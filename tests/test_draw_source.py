"""``DrawSource`` — one record per draw: the drawn generator's outputs and its settings file."""

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import List

import confluid
import pytest

from recordstream.core.stream import Stream
from recordstream.draws import Choice, Draw, Repeat, Uniform
from recordstream.sources import DrawSource
from recordstream.sources.draw import SETTINGS_ENTRY
from tests._draw_toys import ToyDouble, ToyGenerator, ToyNeedsInput, ToyWritesSettings

SPEC: List[Draw] = [
    Choice(field="plan.width"),
    Choice(field="plan.level"),
    Repeat(field="plan.slots", count=(0, 4), each=[Choice(field="position")]),
    Uniform(field="gain"),
]


def _source(count: int = 5, seed: int = 3) -> DrawSource:
    return DrawSource(generator=ToyGenerator(), draws=SPEC, count=count, seed=seed)


def test_a_record_holds_the_generators_outputs_and_its_settings_file() -> None:
    record = _source()[0]
    assert set(record) == {"total", SETTINGS_ENTRY}
    rebuilt = confluid.load(record[SETTINGS_ENTRY])
    assert isinstance(rebuilt, ToyGenerator)
    assert rebuilt.run()["total"] == record["total"]
    assert confluid.dump(rebuilt, qualified=True) == record[SETTINGS_ENTRY]


def test_the_settings_file_is_the_drawn_generator() -> None:
    source = _source()
    drawn = source.draw(2).settings
    assert source[2][SETTINGS_ENTRY] == confluid.dump(drawn, qualified=True)


def test_it_has_count_records_and_iterates_them_in_order() -> None:
    source = _source(count=4)
    assert len(source) == 4
    assert [r[SETTINGS_ENTRY] for r in source] == [source[i][SETTINGS_ENTRY] for i in range(4)]


def test_a_record_depends_only_on_the_seed_and_its_index() -> None:
    """Record 3 alone, record 3 after the others, and record 3 of a longer source are the same record — so any
    worker split, and any single example, reproduces."""
    alone = _source(count=5)[3]
    in_order = list(_source(count=5))[3]
    longer = _source(count=50)[3]
    assert alone == in_order == longer
    assert _source(seed=4)[3] != alone


def test_records_differ_from_index_to_index() -> None:
    settings = {r[SETTINGS_ENTRY] for r in _source(count=20)}
    assert len(settings) > 15


def test_an_index_outside_the_count_is_an_index_error() -> None:
    with pytest.raises(IndexError, match=r"DrawSource: index 5 — the source draws 5 records \(0 to 4\)"):
        _source(count=5)[5]


def test_the_outputs_follow_the_generators_keys() -> None:
    source = DrawSource(generator=ToyGenerator(keys={"total": "value"}), draws=SPEC, count=1)
    assert set(source[0]) == {"value", SETTINGS_ENTRY}


def test_it_feeds_a_stream() -> None:
    stream = Stream(source=_source(count=3), ops=[])
    assert [r["total"] for r in stream] == [r["total"] for r in _source(count=3)]


def test_it_is_built_with_no_arguments_and_refuses_a_missing_generator_when_used() -> None:
    source = DrawSource()
    assert len(source) == 1
    with pytest.raises(ValueError, match=r"DrawSource: generator is not set — give the generator to draw"):
        source[0]


def test_a_generator_that_needs_an_input_is_refused() -> None:
    source = DrawSource(generator=ToyNeedsInput(), count=1)
    with pytest.raises(ValueError, match=r"DrawSource: ToyNeedsInput needs the input\(s\) x — a drawn generator runs"):
        source[0]


def test_no_draws_repeats_the_template() -> None:
    source = DrawSource(generator=ToyGenerator(), count=3)
    assert len({r[SETTINGS_ENTRY] for r in source}) == 1


def test_it_is_a_source_node() -> None:
    assert getattr(DrawSource, "__confluid_category__", None) == "source"


def test_a_generator_writing_its_own_settings_entry_is_refused() -> None:
    with pytest.raises(ValueError, match=r"DrawSource: ToyWritesSettings writes an entry named 'settings'"):
        DrawSource(generator=ToyWritesSettings())[0]


def test_the_settings_file_names_every_class_by_its_importable_path() -> None:
    """Never a bare registry name, which is unambiguous only among the classes registered when the record was written
    (``confluid.dump(..., qualified=True)``)."""
    settings = _source()[0][SETTINGS_ENTRY]
    targets = {line.split(":", 1)[1].strip() for line in settings.splitlines() if line.strip().startswith("_target_:")}
    assert "tests._draw_toys.ToyGenerator" in targets
    assert all("." in target for target in targets), targets


def test_the_settings_file_reloads_beside_another_class_of_the_same_name() -> None:
    """A class registered later under the same name — another package installed after the record was written — makes
    the bare name ambiguous; the settings still reload. In a child process, so the namesake never stays registered.
    Measured 2026-10-12: a generator's settings written with one package loaded failed once a second package with a
    class of the same name was (``'Pdsch' is registered by 2 classes, so a bare lookup cannot choose between them``)."""
    settings = _source()[0][SETTINGS_ENTRY]
    child = textwrap.dedent(
        """
        import sys

        import confluid
        import tests._draw_toys  # noqa: F401 - the record's own classes, all registered
        from confluid import configurable


        @configurable(group="namesake")
        class ToyGenerator:
            pass


        @configurable(group="namesake")
        class ToyPlan:
            pass


        print(type(confluid.load(sys.stdin.read())).__name__)
        """
    )
    root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([root, os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run(
        [sys.executable, "-c", child], input=settings, capture_output=True, text=True, env=env, timeout=120
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "ToyGenerator"


class TestARecordIsNamedByWhatDrawsIt:
    """A drawn dataset is named by what makes its records — the generator, the draws and the seed — so two draws never
    share an id (user choice 2026-12-01). Measured before: two seeds were both ``#0`` … ``#4``, and a ``Derive`` handed
    the second seed's records the first seed's kept values."""

    def test_its_records_are_named_by_the_generator_and_a_hash_of_its_settings(self) -> None:
        from recordstream.record_id import record_ids

        ids = record_ids(_source(count=3))
        assert re.fullmatch(r"draw:ToyGenerator/[0-9a-f]{16}#0", ids[0]), ids[0]
        assert [i.rsplit("#", 1)[1] for i in ids] == ["0", "1", "2"]
        assert len({i.rsplit("#", 1)[0] for i in ids}) == 1

    def test_the_same_settings_give_the_same_name_another_seed_draw_or_generator_another(self) -> None:
        name = _source().dataset_uri
        assert DrawSource(generator=ToyGenerator(), draws=list(SPEC), count=5, seed=3).dataset_uri == name
        assert _source(seed=4).dataset_uri != name
        assert DrawSource(generator=ToyGenerator(), draws=SPEC[:-1], count=5, seed=3).dataset_uri != name
        assert DrawSource(generator=ToyGenerator(repeats=2), draws=SPEC, count=5, seed=3).dataset_uri != name

    def test_more_records_keep_the_names_of_the_ones_already_drawn(self) -> None:
        from recordstream.record_id import record_ids

        assert record_ids(_source(count=50))[:5] == record_ids(_source(count=5))  # record i is the same record

    def test_a_kept_value_is_never_handed_to_another_draws_record(self, tmp_path: Path) -> None:
        from recordstream import IdentifiedSource
        from recordstream.ops.derive import Derive
        from recordstream.storage.derived import DerivedStore

        def kept(seed: int) -> List[float]:
            store = DerivedStore(root=str(tmp_path / "kept"))
            derive = Derive(ops=[ToyDouble()], outputs=["twice"], store=store)
            return [r["twice"] for r in Stream(IdentifiedSource(source=_source(seed=seed)), ops=[derive])]

        first, second = kept(3), kept(4)
        assert second == [2 * r["total"] for r in _source(seed=4)] != first

    def test_with_no_generator_there_is_nothing_to_name(self) -> None:
        assert DrawSource().dataset_uri is None
