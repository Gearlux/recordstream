"""``DrawView`` — a record's drawing written as a plain picture entry."""

from typing import Dict, Optional

from confluid import configurable

from recordstream.describe import DEFAULT_PICTURE
from recordstream.items import Image, Record
from recordstream.transform import Transform
from recordstream.views import ImageView, View, ViewError, views_of

__all__ = ["DrawView"]


@configurable(category="op", group="view")
class DrawView(Transform):
    """Write the record's drawing as a picture: an ``Image`` of ``(H, W, 3)`` uint8, with no layers on it.

    The drawing is the one :func:`~recordstream.views.views_of` answers, at its own size, in its colormap and over the
    range it states. A plane of values is coloured; a picture in colour is written as it is. The boxes and masks lying
    on the drawing are left out. A record already holding ``output`` is passed on as it is: a picture a type
    optimised stays the picture.

    Args:
        view: The view that draws instead of the record's own; ``None`` draws as the record's default.
        output: The entry the picture is written to.
        picture: The entry a record's default picture is expected under.

    Raises:
        ViewError: Nothing draws the record.
    """

    def __init__(self, view: Optional[View] = None, output: str = DEFAULT_PICTURE, picture: str = DEFAULT_PICTURE):
        super().__init__()
        self.view = view
        self.output = output
        self.picture = picture

    @property
    def produces(self) -> Dict[str, str]:  # type: ignore[override]  # the entry and its type, as ImageFromFile's
        """``{output: "Image"}`` — the entry this op leaves a picture in, so a chain after it is checked against it
        (a graph's stage contracts stop at the first op that says nothing of what it writes). A property: it follows
        :attr:`output`."""
        return {self.output: "Image"}

    def __call__(self, record: Record) -> Record:
        if self.output in record:
            return record
        drawing = views_of(record, own=self.view, picture=self.picture).drawing
        if drawing is None:
            raise ViewError(
                f"DrawView: nothing draws the record — it holds {', '.join(str(key) for key in record)}, "
                "and no view, picture or declared drawing covers them"
            )
        raster = drawing.render(record)
        colormap = getattr(drawing, "colormap", None) or ImageView().colormap
        return {**record, self.output: Image(raster.rgb(colormap, low=raster.low, high=raster.high))}
