"""Item types that say how they are drawn, as a domain package ships them (``tests/test_views.py``, ``views_of``).

``Wave`` declares the view that draws it (``drawing``, a class path) and its two plot graphs (``plots``, read beside
this module: ``plots/level.yaml``, ``plots/spread.yaml``, each a contract reading ``{input: Wave}``). ``WaveView`` is
the view ``Wave`` names, registered as a domain's views are, so ``views_for`` offers it for every ``Wave`` entry and
for no other. A subclass declared in another module (``tests/test_views.py``) inherits both.
"""

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np
from confluid import configurable

from recordstream.describe import Field
from recordstream.items import get_item_type, register_item
from recordstream.payloads import Raster
from recordstream.views import VIEW_CATEGORY, View


@register_item
@dataclass
class Wave:
    """A waveform: its samples, drawn by ``WaveView`` and plotted by the graphs ``plots`` names.

    Attributes:
        samples: The samples, in time order.
    """

    drawing: ClassVar[str] = "tests.view_items.WaveView"
    plots: ClassVar[Tuple[str, ...]] = ("plots/level.yaml", "plots/spread.yaml")

    samples: Any = None


@configurable(category=VIEW_CATEGORY)
class WaveView(View):
    """A wave drawn as a strip one cell high, its samples left to right.

    Args:
        entry: The record entry to draw.
        colormap: The colormap the strip is coloured in.
    """

    @classmethod
    def draws(cls, field: Field) -> bool:
        """Every entry holding a ``Wave``, or an item type made from one."""
        try:
            return issubclass(get_item_type(field.type), Wave)
        except KeyError:
            return False

    def render(self, record: Dict[str, Any], *, size: Optional[Any] = None) -> Raster:
        """The entry's samples as one row of values."""
        strip = np.asarray(record[self.entry].samples, dtype=np.float32).reshape(1, -1)
        return Raster(data=strip, kind="values", low=float(strip.min()), high=float(strip.max()))
