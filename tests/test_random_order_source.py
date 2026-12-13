"""``RandomOrderSource`` — every record of a source once, in a random order that one seed always gives again."""

import pickle

import pytest
from confluid.registry import get_registry

from recordstream import Stream
from recordstream.projection import class_names, project
from recordstream.record_id import record_ids
from recordstream.sources import InterleavedSource, RandomOrderSource
from tests.test_filter_source import _animals

TWENTY = tuple("cat" if place % 4 else "dog" for place in range(20))


class TestTheOrder:
    def test_every_record_is_listed_once_in_another_order(self) -> None:
        view = RandomOrderSource(source=_animals(*TWENTY))
        assert len(view) == 20 and sorted(view.indices) == list(range(20)) and view.indices != list(range(20))

    def test_one_seed_gives_one_order_and_another_seed_another(self) -> None:
        source = _animals(*TWENTY)
        assert RandomOrderSource(source=source, seed=7).indices == RandomOrderSource(source=source, seed=7).indices
        assert RandomOrderSource(source=source, seed=7).indices != RandomOrderSource(source=source, seed=8).indices

    def test_no_record_is_read_to_decide(self) -> None:
        source = _animals(*TWENTY)
        RandomOrderSource(source=source).indices
        assert source.reads == []

    def test_a_worker_is_sent_the_order_decided(self) -> None:
        view = RandomOrderSource(source=_animals(*TWENTY))
        decided = list(view.indices)
        assert pickle.loads(pickle.dumps(view))._indices == decided

    def test_the_classes_take_turns_over_a_random_order_with_random_records_of_each(self) -> None:
        """The two order views chained: cat, dog, cat, dog, … — each the next of its class in the random order."""
        source = _animals(*TWENTY)
        random = RandomOrderSource(source=source, seed=3)
        both = InterleavedSource(source=random, key="animal", per_class=1)
        first = [both[place] for place in range(4)]
        assert [record["animal"].value for record in first] == ["cat", "dog", "cat", "dog"]
        cats = [place for place in random.indices if place % 4]
        assert record_ids(both)[0] == record_ids(source)[cats[0]]


class TestARecordIsTheSourcesOwn:
    def test_ids_and_a_walk_of_some_entries_follow_the_order(self) -> None:
        source = _animals(*TWENTY)
        view = RandomOrderSource(source=source)
        listed = record_ids(source)
        assert record_ids(view) == [listed[place] for place in view.indices]
        assert [r["animal"].value for r in project(view, ("animal",))] == [TWENTY[place] for place in view.indices]
        assert [r["payload"] for r in Stream(source=view)] == [f"DECODED {place}" for place in view.indices]

    def test_it_carries_its_sources_class_names(self) -> None:
        source = _animals(*TWENTY)
        source.class_names = ["cat", "dog"]  # type: ignore[attr-defined]
        assert class_names(RandomOrderSource(source=source)) == ["cat", "dog"]
        assert class_names(RandomOrderSource(source=_animals(*TWENTY))) is None


class TestWhatItRefuses:
    @pytest.mark.parametrize("seed", [True, -1])
    def test_a_seed_that_is_no_whole_number_of_at_least_0(self, seed: object) -> None:
        with pytest.raises(ValueError, match="RandomOrderSource: seed must be a whole number of at least 0"):
            RandomOrderSource(source=_animals(*TWENTY), seed=seed).indices  # type: ignore[arg-type]

    def test_no_source(self) -> None:
        with pytest.raises(TypeError, match="RandomOrderSource.source must be an indexable source"):
            len(RandomOrderSource())


def test_both_order_views_are_offered_as_links_of_a_chain() -> None:
    registry = get_registry()
    offered = {registry.get_class(key) for key in registry.list_classes(category="source", role="chain")}
    assert {InterleavedSource, RandomOrderSource} <= offered
