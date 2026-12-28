import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from image_tools import SIZES, fit, pick_dpi, read, threshold, to_bmp


@pytest.mark.parametrize("shape", [(20, 10), (160, 128), (1000, 30), (30, 1000), (900, 700)])
@pytest.mark.parametrize("size", SIZES.values())
def test_result_always_has_the_exact_size(shape, size):
    assert fit(np.zeros(shape, np.uint8), size).shape == size[::-1]


def test_small_picture_is_centred_on_white():
    result = fit(np.zeros((10, 20), np.uint8), (128, 160))
    rows, cols = np.where(result == 0)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (75, 84, 54, 73)
    assert result[0, 0] == 255


def test_threshold_gives_only_black_and_white():
    grey = np.tile(np.arange(256, dtype=np.uint8), (50, 1))
    assert set(np.unique(threshold(grey))) == {0, 255}
    assert set(np.unique(threshold(grey, blur=True))) == {0, 255}


def test_dpi():
    assert pick_dpi(72) == 72
    assert pick_dpi(1) == 96
    assert pick_dpi(300) == 96


def test_dpi_of_a_real_png():
    file = io.BytesIO()
    Image.new("L", (10, 10)).save(file, "PNG", dpi=(72, 72))
    assert pick_dpi(Image.open(file).info["dpi"][0]) == 72


def test_bmp_can_be_read_again():
    picture = threshold(np.tile(np.arange(200, dtype=np.uint8), (50, 1)))
    assert (read(to_bmp(picture)) == picture).all()


def test_other_files_are_refused():
    assert read(b"") is None
    assert read(b"not a picture") is None
