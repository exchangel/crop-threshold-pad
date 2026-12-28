import io
from pathlib import Path

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

MAIN = str(Path(__file__).parent.parent / "main.py")


def png(width, height, dpi):
    grey = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    file = io.BytesIO()
    Image.fromarray(grey).save(file, "PNG", dpi=(dpi, dpi))
    return file.getvalue()


def test_whole_picture_is_used_and_the_dpi_is_found():
    app = AppTest.from_file(MAIN, default_timeout=30).run()
    assert not app.exception
    app.file_uploader[0].upload("scan.png", png(240, 300, 72), "image/png").run()
    assert not app.exception
    assert [s.value for s in app.slider] == [(0, 240), (0, 300)]
    assert app.radio[0].value == 72


def test_an_empty_crop_says_so():
    app = AppTest.from_file(MAIN, default_timeout=30).run()
    app.file_uploader[0].upload("scan.png", png(240, 300, 96), "image/png").run()
    app.slider[0].set_value((50, 50)).run()
    assert not app.exception
    assert "empty" in app.error[0].value
