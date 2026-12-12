"""The schematic of records: frames and boxes to one scale, drawn from rasters alone."""

import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree

import numpy as np
import pytest

from recordstream.payloads import Axis, Overlay, Raster
from recordstream.views import MIN_FRAME_PX, same_frame_and_boxes, schematic_svg, span_text

SVG = "{http://www.w3.org/2000/svg}"


def raster(
    width: int,
    height: int,
    x: Optional[Axis] = None,
    y: Optional[Axis] = None,
    boxes: Optional[List[List[float]]] = None,
) -> Raster:
    drawn = Raster(data=np.zeros((height, width), dtype=np.float32), kind="values")
    if x is not None:
        drawn.x = x
    if y is not None:
        drawn.y = y
    if boxes is not None:
        drawn.overlays = [Overlay(name="target", boxes=np.array(boxes, dtype=np.float64), canvas=(height, width))]
    return drawn


def _rects(svg: str, name: str) -> List[Any]:
    return [one for one in ElementTree.fromstring(svg).iter(SVG + "rect") if one.get("class") == name]


def frames(svg: str) -> List[Tuple[float, float]]:
    return [(float(one.get("width", 0)), float(one.get("height", 0))) for one in _rects(svg, "frame")]


def boxes(svg: str) -> List[Tuple[float, float]]:
    return [(float(one.get("width", 0)), float(one.get("height", 0))) for one in _rects(svg, "box")]


def frame_tops(svg: str) -> List[float]:
    return [float(one.get("y", 0)) for one in _rects(svg, "frame")]


def box_tops(svg: str) -> List[float]:
    return [float(one.get("y", 0)) for one in _rects(svg, "box")]


def lines(svg: str) -> List[List[str]]:
    """What each ``<text>`` writes, line by line: its ``<tspan>``s, else its own text."""
    found = []
    for one in ElementTree.fromstring(svg).iter(SVG + "text"):
        spans = list(one.iter(SVG + "tspan"))
        found.append([span.text or "" for span in spans] if spans else [one.text or ""])
    return found


def texts(svg: str) -> List[str]:
    """What each ``<text>`` writes, its lines joined by a space."""
    return [" ".join(one) for one in lines(svg)]


def text_boxes(svg: str) -> List[Tuple[float, float, float, float]]:
    """Each ``<text>``'s box ``(left, top, right, bottom)``, estimated: a character is 0.6 of the font size wide, a
    line reaches the font size above its baseline."""
    root = ElementTree.fromstring(svg)
    found = []
    for one in root.iter(SVG + "text"):
        font = float(one.get("font-size", root.get("font-size", 10)))
        anchor = {"start": 0.0, "middle": 0.5, "end": 1.0}[one.get("text-anchor", "start")]
        rows = [(span, span.text or "") for span in one.iter(SVG + "tspan")] or [(one, one.text or "")]
        boxes = []
        for row, text in rows:
            x, y = float(row.get("x", one.get("x", 0))), float(row.get("y", one.get("y", 0)))
            width = len(text) * 0.6 * font
            boxes.append((x - anchor * width, y - font, x - anchor * width + width, y))
        found.append(
            (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        )
    return found


def test_a_raster_spans_what_its_axes_say() -> None:
    one = raster(64, 48, x=Axis(unit="Hz", start=-1e7, step=20e6 / 64), y=Axis(unit="s", start=0.0, step=0.01 / 48))
    assert one.extent() == pytest.approx((-1e7, 0.0, 1e7, 0.01))


def test_an_axis_that_falls_spans_from_its_low_end() -> None:
    one = raster(64, 48, y=Axis(unit="Hz", start=1e7, step=-20e6 / 48))
    assert one.extent()[1::2] == pytest.approx((-1e7, 1e7))


def test_a_span_is_written_with_its_prefix() -> None:
    assert span_text(0.003, "s") == "3 ms"
    assert span_text(2.5e6, "Hz") == "2.5 MHz"
    assert span_text(20e6, "Hz") == "20 MHz"
    assert span_text(640, "px") == "640 px"
    assert span_text(1 / 3, "") == "0.333"
    assert span_text(0, "s") == "0 s"


def test_frames_in_one_unit_share_one_scale_and_keep_their_shape() -> None:
    drawn = frames(schematic_svg(raster(640, 480), [raster(320, 320)]))
    assert drawn[0][0] / drawn[1][0] == pytest.approx(2.0)
    assert drawn[0][1] / drawn[1][1] == pytest.approx(1.5)
    assert drawn[0][0] / drawn[0][1] == pytest.approx(640 / 480)


def test_each_frame_says_its_spans_on_two_lines_across_first() -> None:
    said = lines(schematic_svg(raster(640, 480), [raster(320, 240)]))
    assert ["640 px", "480 px"] in said and ["320 px", "240 px"] in said


def capture(mhz: float, ms: float) -> Raster:
    """A capture's drawing: ``mhz`` across, ``ms`` down."""
    return raster(64, 48, x=Axis(unit="Hz", step=mhz * 1e6 / 64), y=Axis(unit="s", step=ms * 1e-3 / 48))


#: One before and the records after, as a step tried on an example draws them.
CROWDED: Dict[str, Tuple[Raster, Sequence[Raster], int]] = {
    "a capture cut into four alike, and one more": (capture(20, 9.98), [capture(20, 9.98)] * 4, 1),
    "a capture cut into five alike": (capture(20, 9.98), [capture(20, 9.98)] * 5, 0),
    "a capture cut into its boxes' bands": (
        capture(20, 9.98),
        [capture(2.5, 2.87), capture(3.12, 6.88), capture(6.25, 1.97)],
        0,
    ),
    "a picture made into five, and twelve more": (raster(640, 480), [raster(320, 320)] * 5, 12),
    "a capture made into five pictures": (capture(20, 9.98), [raster(320, 320)] * 5, 1),
}


@pytest.mark.parametrize("before, after, more", CROWDED.values(), ids=list(CROWDED))
def test_no_text_overlaps_another_or_leaves_the_drawing(before: Raster, after: Sequence[Raster], more: int) -> None:
    svg = schematic_svg(before, after, more=more)
    width, height = 360, 200  # the default size
    boxes = text_boxes(svg)
    assert len(boxes) == 1 + len(after) + (1 if more else 0) + (1 if after[0].x.unit != before.x.unit else 0)
    for left, top, right, bottom in boxes:
        assert 0 <= left and right <= width and 0 <= top and bottom <= height, (left, top, right, bottom)
    for one, other in itertools.combinations(boxes, 2):
        apart = one[2] <= other[0] or other[2] <= one[0] or one[3] <= other[1] or other[3] <= one[1]
        assert apart, (one, other)


def test_a_box_is_drawn_where_its_overlay_places_it() -> None:
    svg = schematic_svg(raster(640, 480, boxes=[[0, 0, 320, 240]]), [raster(320, 320)])
    (frame_w, frame_h), (box_w, box_h) = frames(svg)[0], boxes(svg)[0]
    assert (box_w / frame_w, box_h / frame_h) == pytest.approx((0.5, 0.5))


def test_a_label_keeps_one_colour_across_the_frames() -> None:
    def labelled(names: List[str]) -> Raster:
        drawn = raster(100, 100)
        boxes = np.array([[10 * place, 0, 10 * place + 5, 5] for place in range(len(names))], dtype=np.float64)
        drawn.overlays = [Overlay(name="target", boxes=boxes, canvas=(100, 100), columns={"label": list(names)})]
        return drawn

    # "a" and "c" hash alike: alone with "b", "c" would take a's colour
    svg = schematic_svg(labelled(["a", "b", "c"]), [labelled(["b", "c"])])
    fills = [one.get("fill") for one in _rects(svg, "box")]
    assert len(fills) == 5
    before_a, _, before_c, _, after_c = fills
    assert before_c == after_c
    assert before_a != before_c


def test_a_box_on_an_axis_that_falls_sits_the_right_way_up() -> None:
    falling = raster(10, 10, y=Axis(unit="px", start=10.0, step=-1.0), boxes=[[0, 8, 10, 10]])
    # y 8 to 10 are the axis's highest values, rows 0-2: drawn at the top of its frame, as the picture draws them
    svg = schematic_svg(falling, [falling])
    assert box_tops(svg)[0] == pytest.approx(frame_tops(svg)[0])


def test_a_frame_too_thin_to_see_is_drawn_a_hair_wide() -> None:
    hz: Dict[str, Any] = dict(x=Axis(unit="Hz", step=20e6 / 64), y=Axis(unit="s", step=0.01 / 48))
    thin = raster(64, 48, x=Axis(unit="Hz", step=1e4 / 64), y=hz["y"])
    assert min(width for width, _ in frames(schematic_svg(raster(64, 48, **hz), [thin]))) >= MIN_FRAME_PX


def test_frames_in_other_units_take_their_own_scale_and_say_so() -> None:
    hz = raster(64, 48, x=Axis(unit="Hz", step=1e5), y=Axis(unit="s", step=1e-4))
    assert "other units" in texts(schematic_svg(hz, [raster(32, 32)]))


def test_records_not_drawn_are_counted() -> None:
    assert "and 5 more" in texts(schematic_svg(raster(8, 8), [raster(8, 8)] * 4, more=5))


def test_the_drawing_is_an_svg_document_with_no_script() -> None:
    svg = schematic_svg(raster(8, 8), [raster(8, 8)])
    assert ElementTree.fromstring(svg).tag.endswith("svg") and "<script" not in svg


def test_values_alone_leave_the_frame_and_the_boxes_as_they_were() -> None:
    one, other = raster(8, 8, boxes=[[1, 1, 4, 4]]), raster(8, 8, boxes=[[1, 1, 4, 4]])
    other.data[:] = 1
    assert same_frame_and_boxes(one, other)
    assert not same_frame_and_boxes(one, raster(8, 8, boxes=[[2, 1, 4, 4]]))
    assert not same_frame_and_boxes(one, raster(8, 4, boxes=[[1, 1, 4, 4]]))


def test_a_unit_that_is_markup_is_written_as_text() -> None:
    odd = Axis(unit="a&b<c", step=1.0)
    svg = schematic_svg(raster(8, 8, x=odd), [raster(8, 8, x=odd)])
    assert "a&b<c" in texts(svg)[0] and "<c" not in svg.replace("&lt;c", "")
    svg = schematic_svg(raster(8, 8, x=Axis(unit="<script>x</script>")), [])
    assert "<script" not in svg
