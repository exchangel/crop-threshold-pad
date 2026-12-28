import io
from pathlib import Path

import streamlit as st
from PIL import Image

from image_tools import SIZES, fit, pick_dpi, read, threshold, to_bmp

HERE = Path(__file__).parent

st.set_page_config(page_title="crop + pad", page_icon=str(HERE / "static/icon.png"))
st.html(HERE / "style.css")
st.html(HERE / "header.html")


def stop():
    """ends the page early, but never without the footer"""
    st.html(HERE / "footer.html")
    st.stop()


file = st.file_uploader("Picture", type=["tif", "tiff", "png", "jpg", "jpeg"])
if file is None:
    st.caption(
        "Crop a picture, turn it into black and white and put it on a white page of a fixed size."
    )
    stop()

data = file.getvalue()
picture = read(data)
if picture is None:
    st.error("This file could not be read as a picture.")
    stop()

dpi = pick_dpi(Image.open(io.BytesIO(data)).info.get("dpi", (96, 96))[0])
height, width = picture.shape

settings, result = st.columns(2, gap="medium")

with settings:
    # new keys for every file, so a new picture starts with its own size and dpi
    key = file.file_id
    x0, x1 = st.slider("Left and right", 0, width, (0, width), key=f"x{key}")
    y0, y1 = st.slider("Top and bottom", 0, height, (0, height), key=f"y{key}")
    dpi = st.radio(
        "Size",
        list(SIZES),
        index=list(SIZES).index(dpi),
        format_func=lambda d: f"{d} dpi, {SIZES[d][0]} × {SIZES[d][1]}",
        key=f"dpi{key}",
    )
    blur = st.toggle("Smooth noise first (Gaussian)")

if x0 == x1 or y0 == y1:
    st.error("The crop is empty. Move the ends of the sliders apart.")
    stop()

cropped = picture[y0:y1, x0:x1]
black_white = threshold(cropped, blur)
final = fit(black_white, SIZES[dpi])

with result:
    st.image(final, caption=f"Result, {SIZES[dpi][0]} × {SIZES[dpi][1]}")
    st.download_button(
        "Download",
        to_bmp(final),
        file_name=f"{Path(file.name).stem}_final.bmp",
        mime="image/bmp",
        type="primary",
    )

before, after = st.columns(2, gap="medium")
before.image(cropped, caption="Cropped", width="stretch")
after.image(black_white, caption="Black and white", width="stretch")

st.html(HERE / "footer.html")
