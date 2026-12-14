"""The sources a host offers as the links of a chain: registered ``role="chain"``, each reads one ``source``, and the
ones that only select its records — fewer, or in another order — derive from ``KeptSource``."""

import inspect
from typing import Any, List, Type

import pytest
from confluid import get_registry

import recordstream.sources as sources
from recordstream.items import Label, Record
from recordstream.record_id import record_ids
from recordstream.sources.base import KeptSource

RECORDS: List[Record] = [{"class": Label(name), "n": n} for n, name in enumerate("abcab")]


def chain_links() -> List[Type[Any]]:
    """Every source of this package registered with the role."""
    offered = get_registry().list_classes(category="source", role="chain")
    return [getattr(sources, name) for name in sorted(sources.__all__) if name in offered]


def test_the_links_this_package_offers() -> None:
    assert {one.__name__ for one in chain_links()} == {
        "DistinctSource",
        "FilterSource",
        "InterleavedSource",
        "RandomOrderSource",
        "RangeSource",
        "WhereSource",
    }


@pytest.mark.parametrize("link", chain_links(), ids=lambda one: one.__name__)
def test_a_link_reads_one_source_and_builds_with_nothing_set(link: Type[Any]) -> None:
    assert "source" in inspect.signature(link).parameters
    assert link().source is None


@pytest.mark.parametrize("link", chain_links(), ids=lambda one: one.__name__)
def test_the_ones_here_select_so_a_record_keeps_its_id_and_its_value(link: Type[Any]) -> None:
    assert issubclass(link, KeptSource)
    settings = {"key": "class"} if link.__name__ == "InterleavedSource" else {}
    chosen: Any = link(source=RECORDS, **settings)  # type: ignore[call-arg]
    assert sorted(record_ids(chosen)) == sorted(record_ids(RECORDS))
    assert all(record is RECORDS[index] for record, index in zip(chosen, chosen.indices))


def test_a_split_selects_too() -> None:
    assert issubclass(sources.DatasetSplit, KeptSource)


@pytest.mark.parametrize("view", [sources.RangeSource(stop=2), sources.DatasetSplit(val_fraction=0.4, seed=1)])
def test_a_range_and_a_split_hand_on_their_sources_twin_and_entries(view: Any) -> None:
    class Slow:
        produces = {"class": "label"}

        def __len__(self) -> int:
            return len(RECORDS)

        def __getitem__(self, index: int) -> Record:
            raise AssertionError("a record was read whole")

        def for_projection(self) -> List[Record]:
            return RECORDS

    view.source = Slow()
    assert view.produces == {"class": "label"}
    assert [record["n"] for record in view.for_projection()] == view.indices
