# crop + pad

![Before and after in crop + pad](docs/cover.png)

A small tool for scans: crop the picture, turn it into
black and white and get a file of an exact size with a white border.

| choice | size of the result |
| --- | --- |
| 72 dpi | 128 × 160 |
| 96 dpi | 212 × 268 |

The dpi is read from the file, you can change it. Black and white is done with
Otsu's method. If the scan is noisy, it can be smoothed first.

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
