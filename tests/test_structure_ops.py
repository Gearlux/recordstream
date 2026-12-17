"""Structure ops over dict records — RenameField/DropField/CopyField/SelectFields."""

import numpy as np
import pytest

from recordstream import Boxes, Image, Label, Record
from recordstream.core.stream import Stream
from recordstream.ops.structure import (
    BoxesToRecords,
    CopyField,
    DropField,
    KeepAsRead,
    PutField,
    RandomNumber,
    RenameField,
    SelectFields,
    as_read_changes,
    box_rows,
)


def _record() -> Record:
    return {"image": Image(np.zeros((2, 2, 3))), "regions": Boxes(boxes=[[0, 0, 1, 1]]), "class": Label("x")}


class TestRenameField:
    def test_renames_preserving_order(self) -> None:
        out = RenameField(src="regions", dst="boxes")(_record())
        assert "regions" not in out and isinstance(out["boxes"], Boxes)
        assert list(out.keys()) == ["image", "boxes", "class"]  # renamed in place

    def test_rename_onto_existing_replaces(self) -> None:
        out = RenameField(src="class", dst="image")(_record())
        assert isinstance(out["image"], Label)

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="both 'src' and 'dst'"):
            RenameField()(_record())
        with pytest.raises(KeyError, match="unknown key"):
            RenameField(src="nope", dst="x")(_record())


class TestDropField:
    def test_drops(self) -> None:
        out = DropField(key="class")(_record())
        assert "class" not in out and list(out.keys()) == ["image", "regions"]

    def test_missing_raises_unless_ok(self) -> None:
        with pytest.raises(KeyError, match="unknown key"):
            DropField(key="nope")(_record())
        rec = _record()
        assert DropField(key="nope", missing_ok=True)(rec) is rec

    def test_missing_key_config_raises(self) -> None:
        with pytest.raises(ValueError, match="'key'"):
            DropField()(_record())


class TestCopyField:
    def test_copies_same_object(self) -> None:
        out = CopyField(src="regions", dst="regions_backup")(_record())
        assert out["regions_backup"] is out["regions"]  # same value object (values are immutable)

    def test_copy_replaces_existing_dst(self) -> None:
        out = CopyField(src="class", dst="image")(_record())
        assert isinstance(out["image"], Label)

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="both 'src' and 'dst'"):
            CopyField()(_record())
        with pytest.raises(KeyError, match="unknown key"):
            CopyField(src="nope", dst="x")(_record())


class TestSelectFields:
    def test_keeps_only_and_orders(self) -> None:
        out = SelectFields(keys=["class", "image"])(_record())
        assert list(out.keys()) == ["class", "image"]

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="'keys'"):
            SelectFields()(_record())
        with pytest.raises(KeyError, match="unknown keys"):
            SelectFields(keys=["image", "nope"])(_record())


class TestCopyOnWrite:
    def test_ops_never_mutate_the_incoming_record(self) -> None:
        rec = _record()
        RenameField(src="class", dst="klass")(rec)
        DropField(key="class")(rec)
        CopyField(src="class", dst="klass")(rec)
        SelectFields(keys=["image"])(rec)
        assert list(rec.keys()) == ["image", "regions", "class"]  # untouched


def test_configurable_marks() -> None:
    for cls in (RenameField, DropField, CopyField, KeepAsRead, SelectFields):
        assert getattr(cls, "__confluid_category__", None) == "op"
        assert getattr(cls, "__confluid_group__", None) == "structure"


class TestRandomNumber:
    """A number producer — no record anywhere near it."""

    def test_each_call_is_a_fresh_draw_in_range(self) -> None:
        draw = RandomNumber(low=0.25, high=0.75)
        values = [draw() for _ in range(5)]
        assert all(0.25 <= v <= 0.75 for v in values)
        assert len(set(values)) > 1, "calls must draw fresh values"

    def test_a_seed_makes_the_sequence_reproducible(self) -> None:
        first = RandomNumber(seed=7)
        second = RandomNumber(seed=7)
        assert [first() for _ in range(4)] == [second() for _ in range(4)]

    def test_the_value_output_is_one_draw(self) -> None:
        """The declared @output a canvas can wire — NOTE it folds to a FROZEN literal at
        export; wire the NODE itself (the object output) for a fresh draw per record."""
        value = RandomNumber(low=0.0, high=1.0, seed=1).value
        assert isinstance(value, float) and 0.0 <= value <= 1.0

    def test_zero_arg_construction_is_legal(self) -> None:
        assert RandomNumber().low == 0.0


class TestPutField:
    """`record + value + name` — the one generic way to stamp a value into a record."""

    def test_a_plain_value_is_stored_under_the_key(self) -> None:
        out = PutField(key="score", value=0.7)(_record())
        assert out["score"].value == 0.7
        assert set(out) == set(_record()) | {"score"}

    def test_a_CALLABLE_value_is_drawn_PER_RECORD(self) -> None:
        """The wire that matters: a RandomNumber node feeding PutField must yield a
        different draw for each record, never one frozen number for the whole dataset."""
        put = PutField(key="score", value=RandomNumber(seed=7))
        scores = [put(_record())["score"].value for _ in range(4)]
        assert len(set(scores)) > 1

    def test_an_existing_key_is_replaced_dict_semantics(self) -> None:
        """PUT means put: a model re-stamping its own entry on a second pass must not fail.
        Protecting the gt is the prediction convention's job, not this op's."""
        out = PutField(key="class", value=1)(_record())
        assert out["class"].value == 1

    def test_an_empty_key_is_refused(self) -> None:
        with pytest.raises(ValueError, match="key"):
            PutField(value=1)(_record())

    def test_a_missing_value_is_refused_not_stored_as_none(self) -> None:
        with pytest.raises(ValueError, match="value"):
            PutField(key="score")(_record())

    def test_zero_arg_construction_is_legal(self) -> None:
        assert PutField().key == ""


class TestBoxesToRecordsMakesARecordPerBox:
    _PICTURE = "file:///data/pictures#a/1.png"

    def _picture(self, **more: object) -> Record:
        found = Boxes(
            boxes=[[0.0, 0.0, 32.0, 16.0], [16.0, 32.0, 64.0, 64.0]],
            labels=[3, 5],
            scores=[0.9, 0.4],
            canvas=(64, 64),
            classes=["a", "b"],
        )
        vectors = np.array([[0.5, 0.0], [2.0, 2.5]])
        return {"record_id": self._PICTURE, "image": 1, "target": found, "box_latent": vectors, **more}

    def test_each_box_becomes_a_record_named_by_its_picture_and_its_place(self) -> None:
        first, second = BoxesToRecords(boxes="target", rows={"box_latent": "latent"})(self._picture())
        assert first["record_id"] == f"{self._PICTURE}@target.0" and second["record_id"] == f"{self._PICTURE}@target.1"
        assert first["parent_id"] == second["parent_id"] == self._PICTURE
        assert sorted(first) == ["box", "latent", "lineage", "parent_id", "record_id"]  # nothing else of the picture
        assert first["box"] == Boxes(
            boxes=[[0.0, 0.0, 32.0, 16.0]], labels=[3], scores=[0.9], canvas=(64, 64), classes=["a", "b"]
        )
        assert second["box"].boxes == [[16.0, 32.0, 64.0, 64.0]] and second["box"].labels == [5]
        assert first["latent"].tolist() == [0.5, 0.0] and second["latent"].tolist() == [2.0, 2.5]

    def test_the_box_alone_and_what_is_kept_of_the_picture(self) -> None:
        (alone, _) = BoxesToRecords()(self._picture())
        assert sorted(alone) == ["box", "lineage", "parent_id", "record_id"]
        (kept, _) = BoxesToRecords(keep=["image"], output="object")(self._picture())
        assert kept["image"] == 1 and kept["object"].labels == [3] and "box" not in kept

    def test_what_is_kept_beside_each_box_follows_it(self) -> None:
        picture = self._picture()
        picture["target"].extras.update({"area": [512.0, 1536.0], "level": np.array([0, 1]), "note": "abc"})
        _, second = BoxesToRecords()(picture)
        assert second["box"].extras["area"] == [1536.0] and second["box"].extras["level"].tolist() == [1]
        assert second["box"].extras["note"] == "abc"

    def test_arrays_stay_arrays(self) -> None:
        picture = self._picture()
        picture["target"] = Boxes(boxes=np.array([[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0]]), labels=np.array([3, 5]))
        _, second = BoxesToRecords()(picture)
        assert isinstance(second["box"].boxes, np.ndarray) and second["box"].boxes.tolist() == [[1.0, 1.0, 3.0, 3.0]]
        assert second["box"].labels.tolist() == [5] and second["box"].scores is None

    def test_the_rows_alone_are_what_each_boxs_record_holds(self) -> None:
        picture = self._picture()
        picture["target"].extras.update({"area": [512.0, 1536.0], "note": "abc"})
        rows = box_rows(picture["target"])
        assert rows == [record["box"] for record in BoxesToRecords()(picture)]  # one rule, written once
        assert rows[1].boxes == [[16.0, 32.0, 64.0, 64.0]] and rows[1].labels == [5] and rows[1].scores == [0.4]
        assert rows[1].extras == {"area": [1536.0], "note": "abc"}
        assert rows[1].canvas == (64, 64) and rows[1].classes == ["a", "b"]
        assert box_rows(Boxes(boxes=[], canvas=(64, 64))) == []
        assert len(picture["target"].boxes) == 2  # the set handed in is left as it was

    def test_two_sets_of_boxes_of_one_picture_never_share_an_id(self) -> None:
        picture = self._picture(predictions=Boxes(boxes=[[1.0, 1.0, 2.0, 2.0]]))
        labelled = [record["record_id"] for record in BoxesToRecords(boxes="target")(picture)]
        found = [record["record_id"] for record in BoxesToRecords(boxes="predictions")(picture)]
        assert found == [f"{self._PICTURE}@predictions.0"] and not set(found) & set(labelled)

    def test_a_picture_without_boxes_gives_no_record(self) -> None:
        picture = self._picture(target=Boxes(boxes=[], canvas=(64, 64)), box_latent=np.zeros((0, 2)))
        assert BoxesToRecords(rows={"box_latent": "latent"})(picture) == []

    def test_the_steps_after_it_run_once_per_box(self) -> None:
        other = {**self._picture(), "record_id": "file:///data/pictures#a/2.png"}
        other["target"] = Boxes(boxes=[[40.0, 40.0, 41.0, 41.0]])
        other["box_latent"] = np.array([[2.0, 2.0]])
        ops = [BoxesToRecords(rows={"box_latent": "latent"}), PutField(key="seen", value=1)]
        stream = Stream(source=[self._picture(), other], ops=ops)
        records = list(stream)
        assert [record["record_id"] for record in records] == [
            f"{self._PICTURE}@target.0",
            f"{self._PICTURE}@target.1",
            "file:///data/pictures#a/2.png@target.0",
        ]
        assert all(record["seen"].value == 1 for record in records)
        with pytest.raises(TypeError, match="expanding op 'BoxesToRecords'"):
            len(stream)

    def test_what_cannot_be_made_a_record_is_refused(self) -> None:
        picture = self._picture()
        with pytest.raises(KeyError, match="carries no 'record_id' entry"):
            BoxesToRecords()({key: value for key, value in picture.items() if key != "record_id"})
        with pytest.raises(ValueError, match=r"record has no field 'boxes' \(fields: "):
            BoxesToRecords(boxes="boxes")(picture)
        with pytest.raises(ValueError, match="'image' holds a int, not a Boxes"):
            BoxesToRecords(boxes="image")(picture)
        with pytest.raises(ValueError, match=r"record has no field 'absent' \(fields: "):
            BoxesToRecords(rows={"absent": "latent"})(picture)
        with pytest.raises(ValueError, match=r"'box_latent' holds 3 row\(s\) for the 2 box\(es\) of 'target'"):
            BoxesToRecords(rows={"box_latent": "latent"})({**picture, "box_latent": np.zeros((3, 2))})
        with pytest.raises(ValueError, match=r"record has no field 'file' \(fields: "):
            BoxesToRecords(keep=["file"])(picture)


class TestKeepAsRead:
    """The record as read, kept for a sink that writes only what changed since (``as_read_changes``)."""

    def test_the_record_as_read_is_kept_and_no_value_copied(self) -> None:
        rec = _record()
        out = KeepAsRead()(rec)
        assert out["as_read"] == rec and all(out["as_read"][key] is rec[key] for key in rec)
        assert list(out) == ["image", "regions", "class", "as_read"]

    def test_a_copy_kept_before_is_not_kept_in_the_new_one(self) -> None:
        out = KeepAsRead()(KeepAsRead()(_record()))
        assert "as_read" not in out["as_read"]

    def test_an_entry_is_changed_when_it_is_another_object_and_gone_when_only_the_copy_holds_it(
        self,
    ) -> None:
        kept = KeepAsRead()(_record())
        later = {
            **DropField(key="class")(kept),
            "regions": Boxes(boxes=[[0, 0, 2, 2]]),
            "score": 0.5,
        }

        said = as_read_changes(later)
        assert said.changed == ("regions", "score") and said.gone == ("class",)
        assert set(said.record) == {"image", "regions", "score"}

    def test_nothing_changed_is_nothing_changed(self) -> None:
        said = as_read_changes(CopyField(src="class", dst="class")(KeepAsRead()(_record())))
        assert said.changed == () and said.gone == ()

    def test_what_changed_is_told_after_a_record_went_to_a_worker_and_back(
        self,
    ) -> None:
        import pickle

        kept = KeepAsRead()(_record())
        back = pickle.loads(pickle.dumps({**kept, "regions": Boxes(boxes=[[0, 0, 2, 2]])}))
        assert as_read_changes(back).changed == ("regions",)

    def test_a_record_without_the_copy_is_refused_naming_the_step(self) -> None:
        with pytest.raises(ValueError, match=r"KeepAsRead\(entry='kept'\)"):
            as_read_changes(_record(), "kept")
        with pytest.raises(ValueError, match="'entry'"):
            KeepAsRead(entry="")(_record())


class TestSetRange:
    """``SetRange(field, low, high)``: the range an item's values are read over, each end a number or a record
    entry's value; the item's data and its other attributes as they were."""

    def test_an_end_is_read_from_a_record_entry_and_the_other_given_as_a_number(self) -> None:
        import numpy as np

        from recordstream.items import Image
        from recordstream.ops.structure import SetRange

        plane = np.zeros((4, 4), dtype=np.float32)
        record: Record = {"image": Image(plane, layout="HWC"), "picture_floor": -71.5}
        out = SetRange(field="image", low="picture_floor", high=-10)(record)
        assert (out["image"].low, out["image"].high) == (-71.5, -10.0)
        assert out["image"].layout == "HWC" and np.shares_memory(np.asarray(out["image"]), plane)
        assert record["image"].low is None  # the record handed in is left as it was

    def test_an_end_left_out_is_left_as_the_item_has_it(self) -> None:
        import numpy as np

        from recordstream.items import Image, Label
        from recordstream.ops.structure import SetRange

        record = {"image": Image(np.zeros((2, 2), dtype=np.float32), high=0.0), "floor": Label(-60.0)}
        out = SetRange(field="image", low="floor")(record)
        assert (out["image"].low, out["image"].high) == (-60.0, 0.0)

    def test_an_item_with_no_range_or_a_missing_entry_is_refused_by_name(self) -> None:
        import numpy as np

        from recordstream.items import Image, Mask
        from recordstream.ops.structure import SetRange

        with pytest.raises(ValueError, match="'mask'.*Mask.*low / high"):
            SetRange(field="mask", low=0)({"mask": Mask(np.zeros((2, 2), dtype=np.int64))})
        with pytest.raises(ValueError, match="no entry 'floor'"):
            SetRange(field="image", low="floor")({"image": Image(np.zeros((2, 2), dtype=np.float32))})
        with pytest.raises(ValueError, match="'field'"):
            SetRange(low=0)({"image": Image(np.zeros((2, 2), dtype=np.float32))})
