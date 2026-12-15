"""Inference as an op: ``ModelPredict`` stamps a model's output back onto the record.

A pipeline that carries this op IS the predictions flow — a viewer executes it per
record and reads the stamped fields as layers; ``recordstream run`` executes the same
document offline. The model is duck-typed (any callable), so none of this needs torch.
"""

from typing import Any, Dict

import numpy as np
import pytest

from recordstream.items import Boxes, Embedding, Label
from recordstream.ops.predict import CutScores, ModelPredict


class _Classifier:
    """logits [1, 2] favouring class 1; counts solidify() calls (the lazy checkpoint load)."""

    seen: Any = None  # the batch the (optionally monkeypatched) forward received

    def __init__(self) -> None:
        self.solidified = 0
        self.calls = 0

    def solidify(self) -> None:
        self.solidified += 1

    def __call__(self, batch: Any) -> np.ndarray:
        self.calls += 1
        return np.array([[0.1, 2.0]])


class TestModelPredict:
    def test_classification_stamps_a_label_and_solidifies_once(self) -> None:
        model = _Classifier()
        op = ModelPredict(model=model, kind="classification")
        record = {"image": np.zeros((8, 12)), "class": 0}
        out = op(record)
        assert isinstance(out["predict"], Label) and out["predict"].value == 1
        assert "predict" not in record  # a new dict — the input record is never mutated
        op(record)
        assert model.solidified == 1 and model.calls == 2  # the checkpoint loads once, not per record

    def test_detection_stamps_boxes_with_the_images_canvas(self) -> None:
        def model(batch: Any) -> Any:
            return {"boxes": [[[1.0, 2.0, 5.0, 6.0]]], "scores": [[0.9]], "labels": [[1]]}

        out = ModelPredict(model=model, kind="detection")({"image": np.zeros((8, 12))})
        stamped = out["predict"]
        assert isinstance(stamped, Boxes)
        assert stamped.boxes == [[1.0, 2.0, 5.0, 6.0]] and stamped.scores == [0.9] and stamped.labels == [1]
        assert stamped.canvas is not None and tuple(stamped.canvas) == (8, 12)

    def test_detection_boxes_carry_the_names_the_model_gives_its_classes(self) -> None:
        class Named:
            class_names = ["cat", "dog"]

            def __call__(self, batch: Any) -> Any:
                return {"boxes": [[[1.0, 2.0, 5.0, 6.0]]], "scores": [[0.9]], "labels": [[1]]}

        named = ModelPredict(model=Named(), kind="detection")({"image": np.zeros((8, 12))})["predict"]
        assert named.classes == ["cat", "dog"] and named.labels == [1]
        unnamed = ModelPredict(model=lambda b: Named()(b), kind="detection")({"image": np.zeros((8, 12))})["predict"]
        assert unnamed.classes is None

    def test_segmentation_argmaxes_logits_into_an_int_mask(self) -> None:
        logits = np.zeros((1, 2, 4, 6))
        logits[0, 1, :2] = 5.0  # top rows are class 1
        out = ModelPredict(model=lambda b: logits, kind="segmentation")({"image": np.zeros((4, 6))})
        mask = out["predict_mask"]
        assert mask.shape == (4, 6) and mask.dtype == np.int64
        assert mask[0, 0] == 1 and mask[3, 0] == 0

    def test_restoration_moves_channels_last(self) -> None:
        out = ModelPredict(model=lambda b: np.ones((1, 3, 4, 6)), kind="restoration")({"image": np.zeros((4, 6))})
        assert out["predict"].shape == (4, 6, 3)

    def test_an_embedding_is_each_records_row_as_an_embedding(self) -> None:
        def encoder(batch: Any) -> Any:
            return np.stack([np.full(4, float(picture.sum())) for picture in batch])

        op = ModelPredict(model=encoder, kind="embedding", output="latent")
        first, second = op.predict_batch([{"image": np.ones((2, 2))}, {"image": np.zeros((2, 2))}])
        assert isinstance(first["latent"], Embedding) and first["latent"].tolist() == [4.0, 4.0, 4.0, 4.0]
        assert second["latent"].tolist() == [0.0, 0.0, 0.0, 0.0]
        assert "score" not in first, "a confidence is a classifier's"

    def test_an_embedding_that_is_no_vector_is_refused_in_words(self) -> None:
        op = ModelPredict(model=lambda batch: np.zeros((1, 8, 7, 7)), kind="embedding")
        with pytest.raises(ValueError, match=r"embedding.*one vector per record.*\(8, 7, 7\)"):
            op({"image": np.zeros((2, 2))})

    def test_bad_kind_and_missing_pieces_are_located_value_errors(self) -> None:
        with pytest.raises(ValueError, match="kind"):
            ModelPredict(kind="nope")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="model"):
            ModelPredict(kind="classification")({"image": np.zeros((2, 2))})
        with pytest.raises(ValueError, match="no field 'image'"):
            ModelPredict(model=_Classifier())({"other": 1})


class TestClassificationScore:
    def test_the_confidence_rides_beside_the_label(self) -> None:
        out = ModelPredict(model=_Classifier(), kind="classification", output="class")({"image": np.zeros((8, 12))})
        assert out["class"].value == 1
        expected = float(np.exp(2.0) / (np.exp(0.1) + np.exp(2.0)))
        assert isinstance(out["score"], Label) and abs(out["score"].value - expected) < 1e-9

    def test_an_empty_score_key_disables_it(self) -> None:
        out = ModelPredict(model=_Classifier(), kind="classification", score="")({"image": np.zeros((8, 12))})
        assert "score" not in out

    def test_probability_outputs_keep_their_own_confidence(self) -> None:
        out = ModelPredict(model=lambda batch: np.array([[0.25, 0.75]]), kind="classification")(
            {"image": np.zeros((4, 4))}
        )
        assert abs(out["score"].value - 0.75) < 1e-9


class TestTheDeviceIsSelectableAndLimitedToTheMachine:
    def test_an_unknown_device_name_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match="device"):
            ModelPredict(device="tpu")  # type: ignore[arg-type]

    def test_auto_resolves_to_an_available_device(self) -> None:
        from recordstream.ops.predict import available_devices

        op = ModelPredict(model=_Classifier(), kind="classification")
        assert op._resolve_device() in available_devices()

    @pytest.mark.parametrize(
        ("named", "machine", "expected"),
        [
            # A device the machine has is used as written.
            ("cuda", ["cpu", "cuda"], "cuda"),
            ("mps", ["cpu", "mps"], "mps"),
            ("cpu", ["cpu", "cuda", "mps"], "cpu"),  # an explicit CPU is never moved to a GPU
            # One it lacks: the machine's accelerator, CUDA before MPS, else the CPU.
            ("cuda", ["cpu", "mps"], "mps"),
            ("mps", ["cpu", "cuda"], "cuda"),
            ("cuda", ["cpu"], "cpu"),
            ("mps", ["cpu"], "cpu"),
            # auto: the best device present.
            ("auto", ["cpu", "cuda", "mps"], "cuda"),
            ("auto", ["cpu", "mps"], "mps"),
            ("auto", ["cpu"], "cpu"),
        ],
    )
    def test_a_named_device_the_machine_lacks_falls_back_to_its_accelerator_then_the_cpu(
        self, monkeypatch: pytest.MonkeyPatch, named: str, machine: "list[str]", expected: str
    ) -> None:
        monkeypatch.setattr("recordstream.ops.predict.available_devices", lambda: list(machine))
        op = ModelPredict(model=_Classifier(), kind="classification", device=named)  # type: ignore[arg-type]
        assert op._resolve_device() == expected
        assert op.device == named  # the setting itself is left as written

    def test_a_fallback_is_said_once_and_a_device_present_is_not(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from loguru import logger

        monkeypatch.setattr("recordstream.ops.predict.available_devices", lambda: ["cpu", "mps"])
        fallback = ModelPredict(model=_Classifier(), kind="classification", device="cuda")
        present = ModelPredict(model=_Classifier(), kind="classification", device="mps")
        seen: "list[str]" = []
        sink = logger.add(lambda message: seen.append(message.record["message"]), level="INFO")
        try:
            fallback._resolve_device()
            fallback._resolve_device()
            present._resolve_device()
        finally:
            logger.complete()
            logger.remove(sink)
        assert [line for line in seen if "ModelPredict" in line] == [
            "ModelPredict: device 'cuda' is not available on this machine — running on mps"
        ]

    def test_the_device_a_model_was_moved_to_is_said_once_it_ran(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("recordstream.ops.predict.available_devices", lambda: ["cpu", "mps"])

        class _Movable(_Classifier):
            def to(self, device: str) -> "_Movable":
                return self

        op = ModelPredict(model=_Movable(), kind="classification", device="cuda")
        assert op.resolved_device == ""
        op({"image": np.zeros((4, 4))})
        assert op.resolved_device == "mps"
        unmoved = ModelPredict(model=_Classifier(), kind="classification")
        unmoved({"image": np.zeros((4, 4))})
        assert unmoved.resolved_device == ""  # a model with no .to runs wherever it puts itself

    def test_a_model_moves_to_the_fallback_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("recordstream.ops.predict.available_devices", lambda: ["cpu"])

        class _Movable(_Classifier):
            def __init__(self) -> None:
                super().__init__()
                self.moved_to: "list[str]" = []

            def to(self, device: str) -> "_Movable":
                self.moved_to.append(device)
                return self

        model = _Movable()
        ModelPredict(model=model, kind="classification", device="cuda")({"image": np.zeros((4, 4))})
        assert model.moved_to == ["cpu"]

    def test_cpu_is_always_available(self) -> None:
        from recordstream.ops.predict import available_devices

        assert "cpu" in available_devices()

    def test_a_model_without_to_ignores_the_device(self) -> None:
        """The CON case: a plain callable (no ``.to``) runs whatever the device says."""
        out = ModelPredict(model=lambda batch: np.array([[1.0, 0.0]]), kind="classification")(
            {"image": np.zeros((4, 4))}
        )
        assert out["predict"].value == 0


class TestWidgetParamsAreAppendOnly:
    def test_score_comes_AFTER_device_in_the_signature(self) -> None:
        """Canvas widget values are POSITIONAL: a saved canvas converted by an older server
        zips values onto the older parameter list, so a param inserted mid-signature shifts
        every later widget (measured live: ``device: 'score'`` → ConstructionError). New
        params are APPENDED — the old prefix then still zips correctly everywhere."""
        import inspect

        names = list(inspect.signature(ModelPredict.__init__).parameters)
        assert names.index("score") > names.index("device")
        assert names[1:6] == ["model", "kind", "key", "output", "device"], "the pre-existing order is frozen"


class TestPredictBatch:
    """ONE forward per chunk of records — `__call__` is a batch of one, so the two paths
    cannot drift; per-record inference is just `batch_size` 1 (user design 2026-08-29)."""

    def test_one_forward_serves_every_record(self) -> None:
        model = _Classifier()
        op = ModelPredict(model=model, kind="classification", output="class")
        records = [{"image": np.full((4, 4), i, dtype=np.float32), "n": i} for i in range(3)]
        model_out = np.array([[0.1, 2.0], [3.0, 0.1], [0.1, 5.0]])

        def forward(self: Any, batch: Any) -> Any:
            self.seen = batch
            return model_out

        model.__class__.__call__ = forward  # type: ignore[method-assign]
        stamped = op.predict_batch(records)
        assert model.seen.shape == (3, 4, 4), "the records were STACKED into one batch"
        assert [r["class"].value for r in stamped] == [1, 0, 1]
        assert [round(float(r["score"].value), 2) > 0 for r in stamped] == [True, True, True]
        assert [r["n"] for r in stamped] == [0, 1, 2], "every other entry rides along per record"

    def test_call_IS_a_batch_of_one(self) -> None:
        op = ModelPredict(model=_Classifier(), kind="classification")
        single = op({"image": np.zeros((4, 4))})
        batched = op.predict_batch([{"image": np.zeros((4, 4))}])[0]
        assert single["predict"].value == batched["predict"].value

    def test_ragged_records_fail_naming_the_shapes_and_the_fix(self) -> None:
        op = ModelPredict(model=_Classifier(), kind="classification")
        records = [{"image": np.zeros((4, 4))}, {"image": np.zeros((8, 8))}]
        with pytest.raises(ValueError, match="resize"):
            op.predict_batch(records)

    def test_an_empty_chunk_is_a_no_op(self) -> None:
        assert ModelPredict(model=_Classifier()).predict_batch([]) == []

    def test_a_missing_field_names_it_like_the_single_path(self) -> None:
        with pytest.raises(ValueError, match="image"):
            ModelPredict(model=_Classifier()).predict_batch([{"other": 1}])

    def test_batch_size_is_a_declared_knob_appended_LAST(self) -> None:
        """0 (default) = no opinion — the RUNNER's default decides; the widget-order rule
        keeps it after every pre-existing param."""
        import inspect

        assert ModelPredict().batch_size == 0
        names = list(inspect.signature(ModelPredict.__init__).parameters)
        assert names.index("batch_size") > names.index("score"), "appended after the pre-existing params"
        assert names.index("frame") > names.index("batch_size"), "each NEW param appends after the last"

    def test_segmentation_debatches_per_row(self) -> None:
        def model(batch: Any) -> np.ndarray:
            n = batch.shape[0]
            logits = np.zeros((n, 2, 2, 2))
            for i in range(n):
                logits[i, i % 2] = 1.0  # row i argmaxes to class i%2
            return logits

        op = ModelPredict(model=model, kind="segmentation")
        stamped = op.predict_batch([{"image": np.zeros((2, 2))} for _ in range(2)])
        assert int(stamped[0]["predict_mask"][0, 0]) == 0 and int(stamped[1]["predict_mask"][0, 0]) == 1


class TestTheFrameKnob:
    """Detection on a RESIZED copy: `frame` names the entry whose size the boxes map back to.

    A DETR-style wrapper postprocesses to its own square resolution; without the mapping the
    stamped boxes (and every IoU downstream) live in model space, not the image's.
    """

    def test_boxes_scale_from_the_model_input_to_the_named_frame(self) -> None:
        def model(batch: Any) -> Any:
            return [{"boxes": [[96.0, 96.0, 192.0, 192.0]], "scores": [0.9], "labels": [1]}]

        record = {
            "image": np.zeros((768, 1536, 3), dtype=np.uint8),  # the ORIGINAL frame
            "model_input": np.zeros((384, 384, 3), dtype=np.float32),  # what the model saw
        }
        out = ModelPredict(model=model, kind="detection", key="model_input", output="target", frame="image")(record)
        stamped = out["target"]
        # x scales by 1536/384 = 4, y by 768/384 = 2
        assert stamped.boxes == [[384.0, 192.0, 768.0, 384.0]]
        assert stamped.canvas == (768, 1536), "the canvas is the FRAME's, not the model input's"
        assert stamped.labels == [1] and stamped.scores == [0.9]

    def test_an_empty_frame_keeps_todays_behaviour(self) -> None:
        def model(batch: Any) -> Any:
            return [{"boxes": [[10.0, 10.0, 20.0, 20.0]], "scores": [0.5], "labels": [0]}]

        record = {"image": np.zeros((100, 200, 3), dtype=np.uint8)}
        out = ModelPredict(model=model, kind="detection")(record)
        assert out["predict"].boxes == [[10.0, 10.0, 20.0, 20.0]] and out["predict"].canvas == (100, 200)

    def test_a_missing_frame_entry_is_refused_by_name(self) -> None:
        def model(batch: Any) -> Any:
            return [{"boxes": [[0.0, 0.0, 1.0, 1.0]]}]

        with pytest.raises(ValueError, match="frame"):
            ModelPredict(model=model, kind="detection", frame="nope")({"image": np.zeros((4, 4))})

    def test_frame_is_appended_last(self) -> None:
        # Widget values are positional, so a parameter is only ever APPENDED: each one keeps its place
        # behind the ones that were there before it.
        import inspect

        assert list(inspect.signature(ModelPredict.__init__).parameters)[-4:] == ["frame", "raw", "taps", "model_frame"]


class TestSolidifyIsAHookNotASwap:
    def test_the_wired_wrapper_stays_the_callable(self) -> None:
        """A wrapper's solidify() may RETURN its inner network (RF-DETR's does) — adopting
        it bypasses the wrapper's own pre/post-processing. The build hook runs; the model
        the graph wired keeps answering."""

        class _Inner:
            def __call__(self, batch: Any) -> Any:  # pragma: no cover - must never be called
                raise AssertionError("the inner network must not replace the wrapper")

        class _Wrapper:
            def __init__(self) -> None:
                self.built = False

            def solidify(self) -> Any:
                self.built = True
                return _Inner()  # returns the inner network, like RF-DETR

            def eval(self) -> None:
                pass

            def __call__(self, batch: Any) -> Any:
                return np.array([[0.2, 0.8]])

        wrapper = _Wrapper()
        out = ModelPredict(model=wrapper, kind="classification")({"image": np.zeros((4, 4))})
        assert wrapper.built and out["predict"].value == 1


class TestDetectionBatchesAreLists:
    def test_the_model_receives_a_list_not_a_stack(self) -> None:
        """The torchvision convention: detection forward(images: List[Tensor])."""
        seen: Dict[str, Any] = {}

        def model(batch: Any) -> Any:
            seen["type"] = type(batch).__name__
            return [{"boxes": [[0.0, 0.0, 1.0, 1.0]], "scores": [0.5], "labels": [0]} for _ in batch]

        records = [{"image": np.zeros((4, 4, 3), dtype=np.float32)} for _ in range(2)]
        out = ModelPredict(model=model, kind="detection").predict_batch(records)
        assert seen["type"] == "list" and len(out) == 2


class TestTheRawOutputAndTheTaps:
    def test_the_raw_output_is_written_beside_the_prediction(self) -> None:
        out = ModelPredict(model=_Classifier(), kind="classification", raw="logits")({"image": np.zeros((8, 12))})
        assert out["logits"].tolist() == [0.1, 2.0] and out["predict"].value == 1

    def test_a_detectors_raw_output_is_its_own_mapping(self) -> None:
        def model(batch: Any) -> Any:
            return [{"boxes": np.array([[1.0, 2.0, 5.0, 6.0]]), "scores": np.array([0.9]), "labels": np.array([1])}]

        out = ModelPredict(model=model, kind="detection", raw="raw")({"image": np.zeros((8, 12))})
        assert sorted(out["raw"]) == ["boxes", "labels", "scores"] and out["raw"]["scores"].tolist() == [0.9]

    def test_nothing_is_written_without_the_settings(self) -> None:
        out = ModelPredict(model=_Classifier(), kind="classification")({"image": np.zeros((8, 12))})
        assert sorted(out) == ["image", "predict", "score"]

    def test_a_tapped_modules_output_is_written_per_record(self) -> None:
        torch = pytest.importorskip("torch")

        class Net(torch.nn.Module):  # type: ignore[name-defined,misc]
            def __init__(self) -> None:
                super().__init__()
                self.body = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(6, 4))
                self.head = torch.nn.Linear(4, 2)

            def forward(self, batch: Any) -> Any:
                return self.head(self.body(batch))

        op = ModelPredict(model=Net(), kind="classification", device="cpu", taps={"latent": "body", "pre": "body.0"})
        records = [{"image": torch.full((2, 3), float(value))} for value in (0.0, 1.0)]
        first, second = op.predict_batch(records)
        assert first["latent"].shape == (4,)
        assert first["pre"].tolist() == [0.0] * 6 and second["pre"].tolist() == [1.0] * 6
        assert not np.allclose(first["latent"], second["latent"])
        again = op(records[1])
        assert np.allclose(again["latent"], second["latent"])  # hooked once: a second call writes one output, not two

    def test_a_tap_naming_no_module_is_refused(self) -> None:
        torch = pytest.importorskip("torch")
        op = ModelPredict(model=torch.nn.Linear(2, 2), kind="classification", device="cpu", taps={"latent": "nowhere"})
        with pytest.raises(ValueError, match="names the module 'nowhere'"):
            op({"image": torch.zeros(2)})
        with pytest.raises(ValueError, match="no get_submodule"):
            ModelPredict(model=_Classifier(), kind="classification", taps={"latent": "x"})({"image": np.zeros(2)})

    def test_a_forward_alone_gives_the_models_tensors_and_keeps_its_graph_when_asked(self) -> None:
        torch = pytest.importorskip("torch")
        net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(6, 4), torch.nn.Linear(4, 2))
        op = ModelPredict(model=net, kind="classification", device="cpu", taps={"latent": "1"})
        batch = torch.ones((3, 2, 3), requires_grad=True)

        out, tapped = op.forward(batch, gradients=True)
        assert out.shape == (3, 2) and tapped["latent"].shape == (3, 4)
        out[:, 1].sum().backward()
        expected = (net[2].weight[1] @ net[1].weight).detach().reshape(2, 3)  # the network is linear
        assert torch.allclose(batch.grad[0], expected, atol=1e-6)

        plain, _ = op.forward(batch)
        assert plain.grad_fn is None and torch.allclose(plain, out)
        assert op.loaded_model() is net and not net.training
        assert np.allclose(op({"image": torch.ones((2, 3))})["latent"], tapped["latent"][0].detach().numpy())


class TestAModelThatResizesInsideItselfSaysWhere:
    class _Halving:
        """Answers one box per picture, and says its network saw each picture at half size."""

        def __call__(self, batch: Any) -> Any:
            self.count = len(batch)
            return [{"boxes": np.array([[0.0, 0.0, 4.0, 4.0]]), "scores": np.array([0.9])} for _ in batch]

        def last_frames(self) -> Any:
            return [(0.5, 0.5, 0.0, 0.0)] * self.count

    def test_the_models_frame_is_written_into_each_record(self) -> None:
        from recordstream.frames import frames_of, map_record_boxes

        op = ModelPredict(model=self._Halving(), kind="detection", model_frame="model")
        first, second = op.predict_batch([{"image": np.zeros((8, 12))}, {"image": np.zeros((8, 12))}])
        assert frames_of(first).into("model") == frames_of(second).into("model") == (0.5, 0.5, 0.0, 0.0)
        assert map_record_boxes(first, [[0, 0, 8, 12]], to="model").tolist() == [[0.0, 0.0, 4.0, 6.0]]

    def test_nothing_is_written_without_the_setting(self) -> None:
        out = ModelPredict(model=self._Halving(), kind="detection")({"image": np.zeros((8, 12))})
        assert "frames" not in out

    def test_a_model_that_cannot_say_is_refused(self) -> None:
        with pytest.raises(ValueError, match="has no last_frames"):
            ModelPredict(model=_Classifier(), kind="classification", model_frame="model")({"image": np.zeros(2)})


class TestATapGivesOneRowPerRecord:
    """A tapped module's output is matched to the records by its rows."""

    def _per_size(self, torch: Any) -> Any:
        class PerSize(torch.nn.Module):  # type: ignore[name-defined,misc]
            """Sends the pictures of each size to its network in a call of their own, as a detector that keeps each
            picture's size does."""

            def __init__(self) -> None:
                super().__init__()
                self.body = torch.nn.Identity()  # the tapped module: gives back what it is handed

            def forward(self, pictures: Any) -> Any:
                for size in sorted({tuple(picture.shape) for picture in pictures}):
                    self.body(torch.stack([picture for picture in pictures if tuple(picture.shape) == size]))
                empty = {"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0), "labels": torch.zeros(0)}
                return [dict(empty) for _ in pictures]

        return PerSize()

    def _records(self, torch: Any) -> "list[Dict[str, Any]]":
        return [{"image": torch.full((1, side, side), value)} for value, side in ((1.0, 2), (3.0, 4), (4.0, 4))]

    def test_a_module_run_on_part_of_the_batch_is_refused_naming_the_tap_and_the_way_out(self) -> None:
        torch = pytest.importorskip("torch")
        op = ModelPredict(model=self._per_size(torch), kind="detection", device="cpu", taps={"seen": "body"})
        records = self._records(torch)
        said = (
            r"tap 'seen' \(body\) gave 2 row\(s\) for a batch of 3 record\(s\).*ran that module 2 times.*batch_size: 1"
        )
        with pytest.raises(ValueError, match=said):
            op.predict_batch(records)
        # Two sizes, one picture each: every call gave one row, and the first record would be handed the other's.
        with pytest.raises(ValueError, match=r"gave 1 row\(s\) for a batch of 2 record\(s\)"):
            op.predict_batch(records[:2])

    def test_one_record_at_a_time_and_a_batch_of_one_size_are_read_as_they_were(self) -> None:
        torch = pytest.importorskip("torch")
        op = ModelPredict(model=self._per_size(torch), kind="detection", device="cpu", taps={"seen": "body"})
        records = self._records(torch)
        assert [float(op(record)["seen"].mean()) for record in records] == [1.0, 3.0, 4.0]
        assert [float(record["seen"].mean()) for record in op.predict_batch(records[1:])] == [3.0, 4.0]

    def test_a_module_run_twice_on_the_whole_batch_writes_its_last_output(self) -> None:
        torch = pytest.importorskip("torch")

        class Twice(torch.nn.Module):  # type: ignore[name-defined,misc]
            """Applies one block twice, each time to the whole batch (a block shared by two levels of a network)."""

            def __init__(self) -> None:
                super().__init__()
                self.block = torch.nn.Identity()

            def forward(self, batch: Any) -> Any:
                return self.block(self.block(batch) + 1.0).flatten(1)[:, :2]

        op = ModelPredict(model=Twice(), kind="classification", device="cpu", taps={"seen": "block"})
        records = [{"image": torch.full((2, 3), value)} for value in (0.0, 1.0)]
        assert [float(record["seen"].mean()) for record in op.predict_batch(records)] == [1.0, 2.0]


class TestCutScoresKeepsTheBoxesThatScoreEnough:
    def _found(self, **more: Any) -> Boxes:
        return Boxes(
            boxes=[[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0], [2.0, 2.0, 4.0, 4.0]],
            labels=[4, 5, 6],
            scores=[0.9, 0.2, 0.5],
            canvas=(8, 12),
            **more,
        )

    def test_a_box_scoring_under_the_threshold_is_dropped_and_one_scoring_it_is_kept(self) -> None:
        found = self._found(classes=["a", "b"])
        out = CutScores(threshold=0.5)({"predict": found, "image": 1})
        kept = out["predict"]
        assert kept.boxes == [[0.0, 0.0, 2.0, 2.0], [2.0, 2.0, 4.0, 4.0]]
        assert kept.labels == [4, 6] and kept.scores == [0.9, 0.5]
        assert kept.canvas == (8, 12) and kept.classes == ["a", "b"] and out["image"] == 1
        assert len(found.boxes) == 3 and found.scores == [0.9, 0.2, 0.5]  # the prediction handed in is left as it was

    def test_the_threshold_decides_how_many_are_kept(self) -> None:
        counts = [
            len(CutScores(keys={"predict": "p"}, threshold=cut)({"p": self._found()})["p"].boxes)
            for cut in (0.0, 0.3, 0.95)
        ]
        assert counts == [3, 2, 0]
        nothing = CutScores(keys={"predict": "p"}, threshold=0.95)({"p": self._found()})["p"]
        assert nothing.boxes == [] and nothing.scores == [] and nothing.canvas == (8, 12)

    def test_what_is_kept_beside_each_box_follows_it_and_what_is_said_of_the_set_stays(self) -> None:
        found = self._found(
            extras={"area": [4.0, 4.0, 4.0], "level": np.array([0, 1, 2]), "checked": True, "note": "abc"}
        )
        kept = CutScores(keys={"predict": "p"}, threshold=0.5)({"p": found})["p"]
        assert kept.extras["area"] == [4.0, 4.0] and kept.extras["level"].tolist() == [0, 2]
        assert kept.extras["checked"] is True and kept.extras["note"] == "abc"

    def test_arrays_stay_arrays(self) -> None:
        found = Boxes(boxes=np.zeros((3, 4)), labels=np.array([4, 5, 6]), scores=np.array([0.9, 0.2, 0.5]))
        kept = CutScores(keys={"predict": "p"}, threshold=0.5)({"p": found})["p"]
        assert isinstance(kept.boxes, np.ndarray) and kept.boxes.shape == (2, 4)
        assert kept.labels.tolist() == [4, 6] and kept.scores.tolist() == [0.9, 0.5]

    def test_it_follows_a_detection_step_by_its_default_entry(self) -> None:
        def model(batch: Any) -> Any:
            boxes = np.array([[1.0, 2.0, 5.0, 6.0], [0.0, 0.0, 1.0, 1.0]])
            return [{"boxes": boxes, "scores": np.array([0.9, 0.1]), "labels": np.array([1, 2])}]

        record = ModelPredict(model=model, kind="detection", raw="raw")({"image": np.zeros((8, 12))})
        out = CutScores()(record)
        assert out["predict"].boxes == [[1.0, 2.0, 5.0, 6.0]] and out["predict"].labels == [1]
        assert out["raw"]["scores"].tolist() == [0.9, 0.1]  # the model's own answer is not cut

    def test_what_cannot_be_cut_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"CutScores needs the input 'predict' \(Boxes\) .* \(it has: image\)"):
            CutScores()({"image": 1})
        with pytest.raises(ValueError, match="must be of type Boxes, but the record entry 'predict' is of type Label"):
            CutScores()({"predict": Label(1)})
        with pytest.raises(ValueError, match="carry no scores"):
            CutScores()({"predict": Boxes(boxes=[[0.0, 0.0, 1.0, 1.0]])})
