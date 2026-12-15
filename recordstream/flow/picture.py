"""A record value as a PICTURE — the PNG a debugger shows beside a traced node's summary.

A summary (type, shape, dtype, range) says that a step ran; a picture says what it made. A value has one when it has a
RASTER by recordstream's one rule (:func:`recordstream.describe.raster_of`): an image, a mask, or an array of numbers
with two dimensions, or three holding its planes — first or last, as the shape or an ``Image``'s declared layout says.
The drawing is the drawing view's (:class:`recordstream.views.ImageView`, in grey), its boxes outlined as every
drawing of recordstream's outlines them (``Raster.outlined``, each box in its type's colour) — so a picture here and a
view anywhere else agree. This module adds the question "does this value have one", the width, and one colour rule of
a grey picture: a box whose type is drawn grey or white is drawn in its set's colour, which the picture never hides.
"""

import io
from typing import Any, Dict, Optional, Sequence, Tuple

from PIL import Image as PILImage

from recordstream.items import Boxes
from recordstream.payloads import BOX_COLOURS, Raster

__all__ = ["picture", "pictured"]

#: The entry the value is drawn from, in the one-entry record the drawing view is handed.
_ENTRY = "picture"


def pictured(value: Any) -> bool:  # any record value
    """Whether ``value`` has a picture: it has a raster (:func:`recordstream.describe.raster_of`)."""
    from recordstream.describe import raster_of  # describe imports the ops, the ops this package

    return raster_of(value) is not None


def picture(value: Any, *, width: Optional[int] = None, boxes: Sequence[Boxes] = ()) -> bytes:  # any record value
    """``value`` as a PNG: an image as it is, a mask black and white, an array of numbers grey from its lowest to
    its highest finite value.

    Args:
        value: The record value — refused with a ``ValueError`` when it has no picture (:func:`pictured`).
        width: The widest the picture may be, in pixels: a wider raster is scaled down, its shape kept; a narrower
            one is never enlarged. ``None`` keeps every pixel.
        boxes: Boxes stated in the raster's own frame, outlined over it (the caller checks the frame).
    """
    from recordstream.views import ImageView  # the one drawing; imported at use, as the renderer

    if not pictured(value):
        raise ValueError(
            f"{type(value).__name__} has no picture — one is drawn of an image, a mask or an array of numbers with two "
            "dimensions, or three holding its planes"
        )
    if width is not None and width < 1:
        raise ValueError(f"width must be 1 or more, got {width}")
    record: Dict[str, Any] = {_ENTRY: value, **{f"boxes{place}": held for place, held in enumerate(boxes)}}
    view = ImageView(entry=_ENTRY, picture=_ENTRY, colormap="gray")
    raster = view.render(record)
    height, across = raster.data.shape[:2]
    if width is not None and across > width:
        raster = view.render(record, size=(width, max(1, round(height * width / across))))
    out = io.BytesIO()
    PILImage.fromarray(raster.outlined(raster.tinted(raster.rgb("gray")), _seen_on_grey(raster))).save(out, "PNG")
    return out.getvalue()


def _seen_on_grey(raster: Raster) -> Dict[str, Dict[Any, Tuple[int, int, int]]]:
    """Each box's colour (``Raster.box_colours``: its type's), but a grey or a white one — a colour the grey picture
    may hold itself — is its set's (``BOX_COLOURS``), so an outline is never lost in the picture."""
    sets = [overlay.name for overlay in raster.overlays if overlay.kind == "boxes"]
    return {
        name: {
            key: BOX_COLOURS[place % len(BOX_COLOURS)] if colour[0] == colour[1] == colour[2] else colour
            for key, colour in raster.box_colours()[name].items()
        }
        for place, name in enumerate(sets)
    }
