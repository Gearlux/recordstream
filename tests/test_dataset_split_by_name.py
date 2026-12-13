"""``DatasetSplit(by="name")``: the part a record lands in comes from the seed and the name of the record it was cut
from, so no change of the list below moves it — a recording's windows in one part, each part in the list's own order —
and ``exact_share``, which holds on to the share instead.

The known source: recordings named by their files, cut into windows named ``<recording id>@<start>:<stop>``."""

from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pytest

from recordstream import Stream
from recordstream.items import Label, Record
from recordstream.processing import DatasetProcessor
from recordstream.record_id import derived_id, record_ids, whole_ids
from recordstream.sources import (
    ConcatSource,
    FilesSource,
    IdentifiedSource,
    PieceSource,
    RangeSource,
    RepeatSource,
    SelectedRecordsSource,
    WhereSource,
)
from recordstream.sources.split import DatasetSplit
from recordstream.sources.where import KeptSource
from recordstream.storage.selected import SelectedRecordsSink


class Recordings:
    """Recordings named by their files; reading one is counted."""

    name = "d"

    def __init__(self, names: Sequence[str], classes: Sequence[str] = ()) -> None:
        self.names = list(names)
        self.classes = list(classes) or ["a"] * len(self.names)
        self.reads = 0

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> Record:
        self.reads += 1
        return {"file": self.names[index], "class": Label(self.classes[index])}

    def record_keys(self) -> List[str]:
        return self.names

    def for_projection(self) -> List[Record]:
        return [{"file": name, "class": Label(one)} for name, one in zip(self.names, self.classes)]


class Windows:
    """``count`` windows of each recording of ``source``: a source that cuts its records of another's."""

    def __init__(self, source: Any, count: int = 4) -> None:
        self.source = source
        self.count = count

    def __len__(self) -> int:
        return len(self.source) * self.count

    def __getitem__(self, index: int) -> Record:
        return {**self.source[index // self.count], "n": index}

    def record_ids(self) -> List[str]:
        return [derived_id(one, f"{n}:{n + 1}") for one in record_ids(self.source) for n in range(self.count)]

    def whole_ids(self) -> List[str]:
        return [one for one in whole_ids(self.source) for _ in range(self.count)]


class Backwards(KeptSource):
    """Every record of its source, the last first."""

    def __init__(self, source: Any) -> None:
        self.source = source

    @property
    def indices(self) -> List[int]:
        return list(range(len(self.source)))[::-1]


NAMES = [f"cap{n}.wav" for n in range(60)]


def parts(source: Any, **settings: Any) -> Dict[str, List[str]]:
    """The record ids of each part."""
    asked: Dict[str, Any] = {"seed": 42, "val_fraction": 0.2, "by": "name", **settings}
    return {
        part: record_ids(DatasetSplit(source=source, split=part, **asked))  # type: ignore[arg-type]
        for part in ("train", "val", "test")
    }


def whole(window: str) -> str:
    return window.rpartition("@")[0]


class TestWhatARecordWasCutFrom:
    def test_a_record_nothing_was_cut_of_names_itself(self) -> None:
        source = Recordings(NAMES[:3])
        assert whole_ids(source) == record_ids(source) == ["d#cap0.wav", "d#cap1.wav", "d#cap2.wav"]

    def test_a_window_names_its_recording_through_every_view(self) -> None:
        windows = Windows(Recordings(NAMES[:3]), 2)
        assert whole_ids(RangeSource(Backwards(windows), start=1, stop=4)) == ["d#cap2.wav", "d#cap1.wav", "d#cap1.wav"]
        joined = ConcatSource([windows, Recordings(["x.wav"])])
        assert whole_ids(joined)[-2:] == ["d#cap2.wav", "d#x.wav"]

    def test_a_piece_names_its_picture_and_a_record_read_again_names_itself(self) -> None:
        pictures = [{"image": np.zeros((4, 6), dtype=np.uint8)}, {"image": np.zeros((4, 4), dtype=np.uint8)}]
        pieces = PieceSource(source=pictures, height=4, width=4)
        assert whole_ids(pieces) == [record_ids(pictures)[n] for n in (0, 0, 1)]
        assert whole_ids(RepeatSource(source=Recordings(NAMES[:2]), times=2)) == ["d#cap0.wav", "d#cap1.wav"] * 2

    def test_a_name_that_holds_the_mark_of_a_window_is_left_whole(self) -> None:
        source = Recordings(["cap@0:4", "cap"])
        assert whole_ids(source) == ["d#cap@0:4", "d#cap"]
        assert whole_ids(Windows(source, 1)) == ["d#cap@0:4", "d#cap"]

    def test_no_record_is_read(self) -> None:
        source = Recordings(NAMES)
        whole_ids(Windows(source))
        assert source.reads == 0


class TestPiecesKeptByTheirIds:
    def test_pieces_read_back_say_which_picture_they_were_cut_from(self, tmp_path: Path) -> None:
        """A dataset that only names the pieces it kept is split by picture, as the pieces themselves are."""
        folder = tmp_path / "pictures"
        folder.mkdir()
        for name in ("a.txt", "b.txt"):
            (folder / name).write_text(name)
        files = FilesSource(root=str(folder), pattern="*.txt")
        pieces = RepeatSource(source=files, times=2)
        sink = SelectedRecordsSink(path=str(tmp_path / "kept"), source=pieces)
        DatasetProcessor(stream=Stream(source=RangeSource(source=pieces, start=1)), sink=sink, workers=1).run()
        kept = SelectedRecordsSource(folder=str(tmp_path / "kept"))
        a, b = record_ids(files)
        assert record_ids(kept) == [b, f"{a}~1", f"{b}~1"]
        assert whole_ids(kept) == [b, a, b]


class TestASplitByName:
    def test_every_record_is_in_one_part_and_each_part_keeps_the_lists_order(self) -> None:
        source = Windows(Recordings(NAMES))
        found = parts(source, test_fraction=0.1)
        ids = record_ids(source)
        assert sorted(one for part in found.values() for one in part) == sorted(ids)
        assert all(part == [one for one in ids if one in set(part)] for part in found.values())
        assert all(found.values())

    def test_the_windows_of_one_recording_stay_together(self) -> None:
        found = parts(Windows(Recordings(NAMES)), test_fraction=0.1)
        held = [{whole(one) for one in part} for part in found.values()]
        assert not held[0] & held[1] and not held[0] & held[2] and not held[1] & held[2]

    def test_another_order_below_moves_no_record_and_is_the_order_of_each_part(self) -> None:
        source = Windows(Recordings(NAMES))
        found, backwards = parts(source), parts(Backwards(source))
        assert backwards == {part: ids[::-1] for part, ids in found.items()}

    def test_fewer_records_below_move_none_of_the_ones_kept(self) -> None:
        source = Windows(Recordings(NAMES, ["a", "b"] * 30))
        found = parts(source)
        fewer = parts(WhereSource(source=source, where={"entry": "class", "is": ["b"]}))
        assert fewer["val"] and fewer["val"] == [
            one for one in found["val"] if one in set(fewer["val"] + fewer["train"])
        ]
        assert set(fewer["val"]) <= set(found["val"]) and set(fewer["train"]) <= set(found["train"])

    def test_by_place_both_move_records_which_is_why_the_setting_exists(self) -> None:
        source = Windows(Recordings(NAMES))
        assert set(parts(source, by="place")["val"]) != set(parts(Backwards(source), by="place")["val"])

    def test_a_larger_share_keeps_the_records_of_the_smaller_and_a_test_part_leaves_val_as_it_is(self) -> None:
        source = Windows(Recordings(NAMES))
        small = parts(source, val_fraction=0.1)
        assert set(small["val"]) < set(parts(source, val_fraction=0.4)["val"])
        assert parts(source, val_fraction=0.1, test_fraction=0.3)["val"] == small["val"]

    def test_another_seed_is_another_split(self) -> None:
        source = Recordings(NAMES)
        assert parts(source)["val"] != parts(source, seed=43)["val"]

    def test_the_share_is_about_the_one_asked(self) -> None:
        source = Recordings([f"cap{n}.wav" for n in range(5000)])
        assert 0.18 < len(parts(source)["val"]) / 5000 < 0.22

    def test_the_parts_are_the_same_on_every_machine(self) -> None:
        """Worked out by hand from sha256 of ``42:<key>``: never Python's own ``hash``, another one per process."""
        import hashlib

        source = Recordings(NAMES)

        def number(name: str) -> float:
            return int.from_bytes(hashlib.sha256(f"42:{name}".encode()).digest()[:8], "big") / 2**64

        assert parts(source)["val"] == [f"d#{name}" for name in NAMES if number(name) < 0.2]

    def test_the_folder_its_files_lie_in_moves_no_record(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A dataset renamed, moved, or lying elsewhere on another machine: its records keep their parts, through every
        source that cuts them and one that reads them back by their ids."""

        def held_out(folder: str) -> List[str]:
            (tmp_path / folder / "a").mkdir(parents=True)
            for name in NAMES:
                (tmp_path / folder / "a" / name).write_text("")
            files = FilesSource(root=str(tmp_path / folder), pattern="**/*.wav")
            kept = DatasetProcessor(
                stream=Stream(source=files),
                sink=SelectedRecordsSink(path=str(tmp_path / f"{folder}-kept"), source=files),
                show_progress=False,
            )
            kept.run()
            read = SelectedRecordsSource(folder=str(tmp_path / f"{folder}-kept"))
            read_in = [files, Windows(files), IdentifiedSource(source=RepeatSource(files, 2)), Windows(read)]
            found = [DatasetSplit(source=one, split="val", val_fraction=0.2, seed=42, by="name") for one in read_in]
            names = [sorted({one.rpartition("/")[2] for one in whole_ids(part)}) for part in found]
            assert names[0] and all(one == names[0] for one in names)
            return names[0]

        outside = held_out("first")
        assert outside == held_out("moved")
        monkeypatch.setenv("DATA_ROOT", str(tmp_path / "root"))
        assert outside == held_out("root/third")

    def test_a_file_listed_by_its_whole_path_goes_by_the_root_it_lies_in(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        found = []
        for root in ("here", "there"):
            (tmp_path / root).mkdir()
            files = [str(tmp_path / root / name) for name in NAMES]
            for file in files:
                Path(file).write_text("")
            monkeypatch.setenv("DATA_ROOT", str(tmp_path / root))
            found.append(parts(FilesSource(files=files))["val"])
        assert found[0] == found[1] and found[0][0].startswith("$DATA_ROOT#")

    def test_no_record_is_read(self) -> None:
        source = Recordings(NAMES)
        parts(Windows(source))
        assert source.reads == 0

    def test_an_entry_to_keep_together_by_is_the_name(self) -> None:
        source = Recordings(NAMES, [f"day{n // 6}" for n in range(60)])
        found = parts(source, group="class", val_fraction=0.3)
        day = {record_ids(source)[n]: n // 6 for n in range(60)}
        assert found["val"] and not {day[one] for one in found["val"]} & {day[one] for one in found["train"]}

    @pytest.mark.parametrize("exact_share", [False, True])
    def test_the_records_cut_from_one_stay_together_whichever_of_them_say_their_group(self, exact_share: bool) -> None:
        """The first window of every recording carries no ``day``; the third says another one than the others."""

        class Some(Windows):
            def __getitem__(self, index: int) -> Record:
                record, window = self.source[index // self.count], index % self.count
                day = f"day{index // self.count // 6}" + ("b" if window == 2 else "")
                return record if window == 0 else {**record, "day": day}

        found = parts(Some(Recordings(NAMES)), group="day", val_fraction=0.3, exact_share=exact_share)
        recordings = {part: {whole(one) for one in ids} for part, ids in found.items()}
        assert not recordings["val"] & recordings["train"]

    def test_a_group_named_by_some_of_its_records_goes_by_the_group(self) -> None:
        class FirstSays(Windows):
            def __getitem__(self, index: int) -> Record:
                record = self.source[index // self.count]
                return {**record, "day": f"day{index // self.count // 6}"} if index % self.count == 0 else record

        source = Recordings(NAMES, [f"day{n // 6}" for n in range(60)])
        asked: Dict[str, Any] = {"val_fraction": 0.3}
        some, every = parts(FirstSays(source), group="day", **asked), parts(Windows(source), group="class", **asked)
        assert some == every and some["val"]


class TestAPartIsNeverLeftEmpty:
    def test_a_held_out_part_is_given_the_recording_nearest_to_it(self) -> None:
        for count in (2, 3, 4):
            for seed in range(20):
                found = parts(Windows(Recordings(NAMES[:count]), 2), val_fraction=0.01, seed=seed)
                assert len(found["val"]) == 2 and len(found["train"]) == 2 * (count - 1)

    def test_train_keeps_one_too(self) -> None:
        for seed in range(20):
            found = parts(Recordings(NAMES[:3]), val_fraction=0.5, test_fraction=0.49, seed=seed)
            assert all(found.values())

    def test_fewer_recordings_than_parts_are_refused(self) -> None:
        with pytest.raises(ValueError, match="leave none for val"):
            parts(Windows(Recordings(NAMES[:1])))

    def test_an_empty_source_has_empty_parts(self) -> None:
        assert parts(Recordings([])) == {"train": [], "val": [], "test": []}


class TestTheExactShare:
    def test_it_is_the_share_asked_whatever_the_seed(self) -> None:
        source = Windows(Recordings(NAMES))
        for seed in range(20):
            found = parts(source, seed=seed, test_fraction=0.1, exact_share=True)
            assert [len(part) for part in found.values()] == [168, 48, 24]
            held = [{whole(one) for one in part} for part in found.values()]
            assert not held[0] & held[1] and not held[0] & held[2] and not held[1] & held[2]

    def test_another_order_below_moves_no_record(self) -> None:
        source = Windows(Recordings(NAMES))
        found = parts(source, exact_share=True)
        assert parts(Backwards(source), exact_share=True) == {part: ids[::-1] for part, ids in found.items()}

    def test_by_place_it_changes_nothing(self) -> None:
        source = Recordings(NAMES)
        assert parts(source, by="place", exact_share=True) == parts(source, by="place")

    def test_a_balanced_split_always_holds_on_to_the_share_and_no_order_moves_a_record(self) -> None:
        source = Windows(Recordings(NAMES, ["a"] * 50 + ["b"] * 10))
        found = parts(source, balance="class")
        assert len(found["val"]) == 48
        assert len([one for one in found["val"] if int(one[5:].partition(".")[0]) >= 50]) == 8  # 2 of the 10 of b
        assert parts(Backwards(source), balance="class") == {part: ids[::-1] for part, ids in found.items()}


class TestWhatIsWrittenWrong:
    def test_a_way_to_go_by_that_is_none_is_refused(self) -> None:
        split = DatasetSplit(source=Recordings(NAMES), val_fraction=0.2, seed=42)
        split.by = "file"  # type: ignore[assignment]
        with pytest.raises(ValueError, match="by must be one of"):
            split.val

    def test_without_by_the_split_is_the_one_it_always_was(self) -> None:
        """The partition every split made before: a seeded shuffle of the places."""
        import random

        shuffled = list(range(60))
        random.Random(42).shuffle(shuffled)
        split = DatasetSplit(source=Recordings(NAMES), seed=42, val_fraction=0.2)
        assert split.train.indices == shuffled[:48] and split.val.indices == shuffled[48:]
