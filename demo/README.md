# In-browser demo

A self-contained page that runs the locked FC-EF model's predictions over four
validation tiles, with a live threshold slider and a precision/recall/F1/IoU
readout. It opens from disk with no server.

## Build it

```bash
make demo CKPT=/path/to/best_model.pt      # writes demo/site/index.html
```

**The page is not tracked, the code to build it is.** `demo/site/` is
gitignored, because the page embeds the checkpoint's predictions and is a build
output, not a source file. Anyone with the locked checkpoint can produce an
identical page from this directory in one command.

The checkpoint itself is excluded from version control along with every other
`.pt` in this project; the locked run is
`results/experiments/full_unet_bce_aug_seed1511_tile256`, and the team member
who executed the locked test holds the weights.

Running `build_demo.py` with **no** checkpoint still produces a page, using
random weights, so the pipeline can be exercised on a machine without the
model. Such a page reports F1 0.000 on every tile and must never be published.
`make demo` refuses to run without `CKPT` for that reason.

## Why the model does not run in the page

onnxruntime-web fetches its WASM binary at runtime, and the artifact sandbox
blocks runtime fetches to CDNs. Inference therefore runs in `build_demo.py`,
and the page ships each tile's probability map as an 8-bit PNG. Thresholding,
the overlay and the metric readout are computed in the browser from those maps,
so the slider is live while every probability still comes from the checkpoint.
Quantising to 8 bits preserves F1 to three decimals.

## Files

| File | What it is |
|---|---|
| `build_demo.py` | Runs the checkpoint over `examples/` and writes the page |
| `template.html` | The page shell; `__DATA__` is replaced with the embedded payload |
| `export_onnx.py` | Exports the same checkpoint to ONNX (~1.9 MB), parity-checked against PyTorch |
| `examples/` | Four 256×256 validation tiles (before, after, ground truth) |
| `site/` | Build output — gitignored |

`export_onnx.py` targets any host that *can* fetch a WASM runtime — a Hugging
Face Space or a plain static site — where arbitrary image upload becomes
possible. It is not needed for the page above.

The example tiles were recovered from
`results/experiments/full_unet_bce_aug_seed1511_tile256/validation_gallery.png`,
which is already in this repository; no additional LEVIR-CD imagery is
redistributed here.
