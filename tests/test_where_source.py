"""``WhereSource`` — the records of a source that meet CONDITIONS on their entries, combined by all, any and not.

The known source: six recordings of an archive, each with a ``standard`` and a ``file`` under its standard's folder;
the archive's cheap twin answers both, and counts every record read in full.
"""

from typing import Any, Dict, Iterator, List

import pytest

from recordstream import Boxes, Label
from recordstream.formats import STAND_IN
from recordstream.record_id import record_ids
from recordstream.sources import FilterSource, WhereSource

FILES = [
    ("WLAN", "WLAN/WLAN/Case0.scp"),
    ("WLAN", "WLAN/WLAN_Long/Case1.scp"),
    ("WLAN", "WLAN/WLAN_Long/Case2.scp"),
    ("BTE", "BTE/BTE/Case0.scp"),
    ("LTE", "LTE/LTE/Case0.scp"),
    ("LTE", "LTE/LTE_Long/Case1.scp"),
]


class _Archive:
    """An indexable source whose full read decodes a payload, and whose twin knows each record's other entries."""

    def __init__(self, records: List[Dict[str, Any]]) -> None:
        self.records = records
        self.reads: List[int] = []

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.reads.append(index)
        return {"payload": f"DECODED {index}", **self.records[index]}

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return (self[index] for index in range(len(self)))

    def record_keys(self) -> List[str]:
        return [str(record["file"]) for record in self.records]

    def for_projection(self) -> List[Dict[str, Any]]:
        return [{"payload": STAND_IN, **record} for record in self.records]


@pytest.fixture
def archive() -> _Archive:
    return _Archive([{"standard": Label(standard), "file": file} for standard, file in FILES])


def kept(archive: _Archive, where: Any) -> List[str]:
    return [str(record["file"]) for record in WhereSource(source=archive, where=where)]


class TestOneCondition:
    def test_is_keeps_the_records_whose_entry_holds_one_of_the_values(self, archive: _Archive) -> None:
        assert kept(archive, {"entry": "standard", "is": ["BTE", "LTE"]}) == [
            "BTE/BTE/Case0.scp",
            "LTE/LTE/Case0.scp",
            "LTE/LTE_Long/Case1.scp",
        ]

    def test_one_value_may_be_written_alone(self, archive: _Archive) -> None:
        assert len(WhereSource(source=archive, where={"entry": "standard", "is": "WLAN"})) == 3

    def test_matches_keeps_the_records_whose_entry_as_text_matches_a_pattern(self, archive: _Archive) -> None:
        assert kept(archive, {"entry": "file", "matches": ["*/WLAN_Long/*", "LTE/*_Long/*"]}) == [
            "WLAN/WLAN_Long/Case1.scp",
            "WLAN/WLAN_Long/Case2.scp",
            "LTE/LTE_Long/Case1.scp",
        ]

    def test_a_pattern_is_matched_case_by_case_and_whole(self, archive: _Archive) -> None:
        with pytest.raises(ValueError, match="wlan_long"):
            WhereSource(source=archive, where={"entry": "file", "matches": "*wlan_long*"}).indices
        with pytest.raises(ValueError, match="WLAN_Long"):
            WhereSource(source=archive, where={"entry": "file", "matches": "WLAN_Long"}).indices

    def test_present_keeps_the_records_that_carry_the_entry_an_empty_set_of_boxes_included(self) -> None:
        boxes = Boxes(boxes=[[0, 0, 1, 1]], labels=[0], classes=["drone"])
        none = Boxes(boxes=[], labels=[], classes=["drone"])
        source = _Archive([{"file": "p0", "target": boxes}, {"file": "p1"}, {"file": "p2", "target": none}])
        assert kept(source, {"entry": "target", "present": True}) == ["p0", "p2"]
        assert kept(source, {"entry": "target", "present": False}) == ["p1"]
        assert kept(source, {"not": {"entry": "target", "present": True}}) == ["p1"]

    def test_present_asks_for_no_labels_on_the_boxes(self) -> None:
        source = _Archive([{"file": "p0", "target": Boxes(boxes=[[0, 0, 1, 1]])}, {"file": "p1"}])
        assert kept(source, {"entry": "target", "present": True}) == ["p0"]

    @pytest.mark.parametrize("present", [True, False])
    def test_present_of_an_entry_no_record_carries_is_refused(self, archive: _Archive, present: bool) -> None:
        with pytest.raises(ValueError, match="where: no record carries 'targets'"):
            WhereSource(source=archive, where={"entry": "targets", "present": present}).indices

    def test_present_is_yes_or_no(self, archive: _Archive) -> None:
        with pytest.raises(ValueError, match="where: present of 'file' is true or false, not 'yes'"):
            WhereSource(source=archive, where={"entry": "file", "present": "yes"}).check()

    def test_a_set_of_boxes_is_a_class_when_one_of_its_boxes_holds_it(self) -> None:
        classes = ["drone", "controller"]
        boxes = [
            Boxes(boxes=[[0, 0, 1, 1]], labels=[0], classes=classes),
            Boxes(boxes=[[0, 0, 1, 1], [1, 1, 2, 2]], labels=[0, 1], classes=classes),
        ]
        source = _Archive([{"file": f"p{place}", "target": one} for place, one in enumerate(boxes)])
        assert kept(source, {"entry": "target", "is": ["controller"]}) == ["p1"]
        assert kept(source, {"entry": "target", "matches": ["contr*"]}) == ["p1"]

    def test_a_record_without_the_entry_meets_no_condition_on_it_and_not_its_negation(self) -> None:
        source = _Archive([{"file": "a", "standard": Label("BTE")}, {"file": "b"}])
        assert kept(source, {"entry": "standard", "is": "BTE"}) == ["a"]
        assert kept(source, {"not": {"entry": "standard", "is": "BTE"}}) == ["b"]


class TestCombined:
    def test_all_keeps_the_records_that_meet_every_condition(self, archive: _Archive) -> None:
        where = {"all": [{"entry": "standard", "is": "WLAN"}, {"entry": "file", "matches": "*_Long/*"}]}
        assert kept(archive, where) == ["WLAN/WLAN_Long/Case1.scp", "WLAN/WLAN_Long/Case2.scp"]

    def test_any_keeps_the_records_that_meet_one(self, archive: _Archive) -> None:
        where = {"any": [{"entry": "standard", "is": "BTE"}, {"entry": "file", "matches": "*/Case2.scp"}]}
        assert kept(archive, where) == ["WLAN/WLAN_Long/Case2.scp", "BTE/BTE/Case0.scp"]

    def test_not_keeps_the_records_that_do_not_meet_it(self, archive: _Archive) -> None:
        where = {"all": [{"entry": "standard", "is": "WLAN"}, {"not": {"entry": "file", "matches": "*_Long/*"}}]}
        assert kept(archive, where) == ["WLAN/WLAN/Case0.scp"]

    def test_groups_nest(self, archive: _Archive) -> None:
        where = {
            "any": [
                {"all": [{"entry": "standard", "is": "LTE"}, {"entry": "file", "matches": "*_Long/*"}]},
                {"entry": "standard", "is": "BTE"},
            ]
        }
        assert kept(archive, where) == ["BTE/BTE/Case0.scp", "LTE/LTE_Long/Case1.scp"]

    def test_no_condition_keeps_every_record_and_reads_none(self, archive: _Archive) -> None:
        empty: Dict[str, Any] = {}
        for where in (None, empty):
            source = WhereSource(source=archive, where=where)
            assert len(source) == 6
        assert archive.reads == []

    def test_it_says_what_a_filter_of_one_entry_says(self, archive: _Archive) -> None:
        one = FilterSource(source=archive, key="standard", values=["WLAN", "LTE"])
        where = WhereSource(source=archive, where={"entry": "standard", "is": ["WLAN", "LTE"]})
        assert where.indices == one.indices


class TestDecidedFromTheListing:
    def test_only_the_entries_named_are_read_through_the_twin_no_record_whole(self, archive: _Archive) -> None:
        where = {"all": [{"entry": "standard", "is": "WLAN"}, {"entry": "file", "matches": "*_Long/*"}]}
        source = WhereSource(source=archive, where=where)
        assert len(source) == 2 and archive.reads == []
        assert source[0]["payload"] == "DECODED 1" and archive.reads == [1], "a kept record is read on demand"

    def test_a_record_keeps_its_id(self, archive: _Archive) -> None:
        source = WhereSource(source=archive, where={"entry": "standard", "is": "LTE"})
        assert record_ids(source) == [ident for ident in record_ids(archive) if "LTE/" in ident]

    def test_its_twin_holds_the_kept_records_and_a_walk_names_only_the_keys_asked(self, archive: _Archive) -> None:
        from recordstream.projection import project

        source = WhereSource(source=archive, where={"entry": "standard", "is": "BTE"})
        assert [str(one["file"]) for one in project(source, ["file"])] == ["BTE/BTE/Case0.scp"]
        assert archive.reads == []


class TestRefused:
    def test_a_value_no_record_holds_names_the_values_held_and_the_condition(self, archive: _Archive) -> None:
        where = {"all": [{"entry": "standard", "is": "WLAN"}, {"not": {"entry": "standard", "is": ["5GNR"]}}]}
        with pytest.raises(ValueError, match=r"where\.all\[1\]\.not: no record's 'standard' holds '5GNR'.*'BTE'"):
            WhereSource(source=archive, where=where).indices

    def test_a_pattern_no_record_matches_names_one_value_there_is(self, archive: _Archive) -> None:
        with pytest.raises(
            ValueError, match=r"where: no record's 'file' matches '\*/Long/\*' — one is 'WLAN/WLAN/Case0"
        ):
            WhereSource(source=archive, where={"entry": "file", "matches": "*/Long/*"}).indices

    def test_conditions_that_together_keep_no_record_are_refused(self, archive: _Archive) -> None:
        where = {"all": [{"entry": "standard", "is": "BTE"}, {"entry": "file", "matches": "*_Long/*"}]}
        with pytest.raises(ValueError, match="together keep none of the 6 records"):
            WhereSource(source=archive, where=where).indices

    @pytest.mark.parametrize(
        "where, said",
        [
            ({"all": {"entry": "standard", "is": "BTE"}}, r"where\.all: a list of conditions"),
            ({"any": []}, r"where\.any: at least one condition"),
            ({"entry": "standard"}, r"where: one of is, matches"),
            ({"entry": "standard", "is": "BTE", "matches": "*"}, r"where: one of is, matches"),
            ({"is": "BTE"}, r"where: name the entry"),
            ({"all": [{"entry": "standard", "is": []}]}, r"where\.all\[0\]: at least one value"),
            ({"some": []}, r"where: a condition is \{entry, is\|matches\|present\}, \{all\}, \{any\} or \{not\}"),
            ({"all": ["standard"]}, r"where\.all\[0\]: a condition is"),
        ],
    )
    def test_a_condition_written_wrong_is_refused_where_it_is(self, archive: _Archive, where: Any, said: str) -> None:
        with pytest.raises(ValueError, match=said):
            WhereSource(source=archive, where=where).indices

    def test_a_condition_written_wrong_is_refused_by_check_with_no_record_read(self, archive: _Archive) -> None:
        with pytest.raises(ValueError, match=r"where\.any\[0\]: name the entry"):
            WhereSource(source=archive, where={"any": [{"is": "BTE"}]}).check()
        WhereSource(source=archive, where={"entry": "standard", "is": "5GNR"}).check()  # a value is the records' to say
        assert archive.reads == []

    def test_building_it_reads_and_checks_nothing(self) -> None:
        WhereSource()
        WhereSource(source=None, where={"some": []})


class TestWrittenInAGraph:
    def test_it_round_trips_through_confluid_yaml_and_keeps_the_same_records(self, archive: _Archive) -> None:
        import confluid

        where = {"all": [{"entry": "standard", "is": ["WLAN"]}, {"not": {"entry": "file", "matches": ["*_Long/*"]}}]}
        built = WhereSource(source=None, where=where)
        again = confluid.load(confluid.dump(built, qualified=True))
        assert isinstance(again, WhereSource) and again.where == where
        again.source = archive
        assert [str(one["file"]) for one in again] == ["WLAN/WLAN/Case0.scp"]
