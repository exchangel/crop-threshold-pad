# crop + pad

![Before and after in crop + pad](docs/cover.png)

A small tool for scans: crop the picture, turn it into
black and white and get a file of an exact size with a white border.

| | |
| --- | --- |
| **What it is for** | Bring scans to one exact size, in black and white, with a white border |
| **Made with** | Python, OpenCV, NumPy, Streamlit |
| **How it works** | Reads the scan in grey, crops it, finds the best border between black and white with Otsu's method, shrinks it without stretching and fills the rest with white |
| **Hardest part** | The dpi in a file is often wrong. PNG files save 72 dpi as 72.009, and some scans say 1 |
| **Tests** | pytest for the exact output size with wide, tall and tiny pictures, for files that are not pictures, and for the page itself |
| **Status** | Finished, runs on your own computer |

| choice | size of the result |
| --- | --- |
| 72 dpi | 128 × 160 |
| 96 dpi | 212 × 268 |

The dpi is read from the file, you can change it. If the scan is noisy, it can be
smoothed first.

## Run it

You need Python 3.10 or newer.

```sh
pip install -r requirements.txt
streamlit run main.py
```

It opens in your browser. The pictures stay on your computer.

## Where things are

- `main.py` the page
- `image_tools.py` the work on the picture
- `tests` run with `pip install -r requirements-dev.txt` and then `pytest`

## License

[MIT](LICENSE)
