"""Summarizing a dataset, and the payloads that are no picture — the runnable twin of ``docs/views.md``'s last parts.

Shows what a viewer asks of a whole dataset:

1. ``summaries_for`` — which summaries its entries allow.
2. ``ClassCounts`` — a ``Table``: the boxes of each class and the records holding one.
3. ``Histogram`` — a ``Series``: the records falling into each bin of a number.
4. ``BoxSizes`` — a ``Scatter``: a point per box, named by the box.
5. A part of the dataset summarized as that part, its boxes keeping the ids they have in the whole.
6. ``payload_json`` — each answer as plain JSON that names its kind, read back by ``payload_from_json``.
7. What a payload refuses where it is built.

Runs end-to-end with no external data.
"""

import json
from typing import Any, Dict, List

import numpy as np

from recordstream import (
    Boxes,
    BoxSizes,
    ClassCounts,
    Histogram,
    Label,
    PayloadError,
    RangeSource,
    Scatter,
    Series,
    Table,
    describe,
    payload_from_json,
    payload_json,
    summaries_for,
)

CLASSES = ["cat", "dog", "bird"]


class Pictures:
    """Four pictures named ``pets``: six boxes — two cats, four dogs, no bird — and one picture without a box."""

    dataset_uri = "pets"

    def __init__(self) -> None:
        def boxes(rows: List[List[int]], labels: List[int]) -> Boxes:
            return Boxes(boxes=rows, labels=labels, classes=CLASSES)

        self.records: List[Dict[str, Any]] = [
            {"boxes": boxes([[0, 0, 10, 20], [5, 5, 25, 15]], [0, 1]), "label": Label(0, CLASSES), "sharpness": 0.1},
            {"boxes": boxes([[0, 0, 4, 4]], [1]), "label": Label(1, CLASSES), "sharpness": 0.2},
            {"boxes": boxes([], []), "label": Label(1, CLASSES), "sharpness": 0.8},
            {
                "boxes": boxes([[2, 2, 12, 8], [0, 0, 30, 30], [1, 1, 3, 5]], [1, 1, 0]),
                "label": Label(0, CLASSES),
                "sharpness": 0.9,
            },
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if not 0 <= index < len(self.records):
            raise IndexError(index)
        return {"image": np.zeros((40, 40, 3), dtype=np.uint8), **self.records[index]}


def main() -> None:
    pictures = Pictures()

    # 1. which summaries the entries allow: the picture itself has none
    allowed = summaries_for(describe(pictures).fields)
    assert allowed == {"boxes": [BoxSizes, ClassCounts], "label": [ClassCounts], "sharpness": [Histogram]}
    print("summaries:", {entry: [summary.__name__ for summary in summaries] for entry, summaries in allowed.items()})

    # 2. a Table — a class the boxes name and nothing is counted for has a row of zeros
    counts = ClassCounts(entry="boxes").summarize(pictures)
    assert isinstance(counts, Table)
    assert counts.rows() == [
        {"class": "cat", "boxes": 2, "records": 2},
        {"class": "dog", "boxes": 4, "records": 3},
        {"class": "bird", "boxes": 0, "records": 0},
    ]
    print("boxes per class:", counts.rows())

    # 3. a Series — x is each bin's leading edge, step its width
    spread = Histogram(entry="sharpness", bins=4).summarize(pictures)
    assert isinstance(spread, Series) and spread.lines["records"].tolist() == [2, 0, 0, 2]
    assert np.allclose(spread.x, [0.1, 0.3, 0.5, 0.7]) and abs((spread.step or 0.0) - 0.2) < 1e-9
    print("sharpness:", [round(edge, 2) for edge in spread.x.tolist()], spread.lines["records"].tolist())

    # 4. a Scatter — a point per box, named as a record made of that box is
    sizes = BoxSizes(entry="boxes").summarize(pictures)
    assert isinstance(sizes, Scatter) and len(sizes.ids) == 6
    assert sizes.ids[:2] == ["pets#0@boxes.0", "pets#0@boxes.1"]
    assert sizes.x.tolist()[:2] == [10.0, 20.0] and sizes.y.tolist()[:2] == [20.0, 10.0] and sizes.value is not None
    print("box sizes:", list(zip(sizes.ids, sizes.x.tolist(), sizes.y.tolist(), sizes.value))[:2])

    # 5. a part of the dataset is summarized as that part — with the ids its boxes have in the whole
    part = RangeSource(pictures, start=2)
    assert ClassCounts(entry="boxes").summarize(part).columns["boxes"] == [1, 2, 0]
    assert BoxSizes(entry="boxes").summarize(part).ids == ["pets#3@boxes.0", "pets#3@boxes.1", "pets#3@boxes.2"]
    print("the last two pictures:", ClassCounts(entry="boxes").summarize(part).rows())

    # 6. one JSON form that names its kind — nothing reading it looks at a shape
    forms = [payload_json(answer) for answer in (counts, spread, sizes)]
    assert [form["payload"] for form in forms] == ["table", "series", "scatter"]
    json.dumps(forms, allow_nan=False)  # plain JSON: a number that is not finite would be null
    again = payload_from_json(json.loads(json.dumps(forms[2])))
    assert isinstance(again, Scatter) and again.ids == sizes.ids
    print("as JSON:", json.dumps(forms[0]))

    # 7. a payload that cannot be what it says is refused where it is built
    for build in (
        lambda: Series(x=[0, 1, 2, 3], lines={"level": [1, 2, 3]}),
        lambda: Scatter(ids=["a", "a"], x=[1, 2], y=[1, 2]),
        lambda: Table(columns={"class": ["cat", "dog"], "boxes": [3]}),
    ):
        try:
            build()
        except PayloadError as refusal:
            print("refused:", refusal)
        else:
            raise AssertionError("a payload that cannot be what it says was built")

    print(
        "[SUCCESS] a dataset summarized as a table, a series and a scatter, each written as JSON that names its kind."
    )


if __name__ == "__main__":
    main()
