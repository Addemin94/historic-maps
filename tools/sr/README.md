# Browser upscaler

`assets/sr/sr.srw` is the model the viewer runs in the browser (`crates/web/src/aisr.rs`) to
show the 1929–35 map past its native zoom 15: each z15 tile, with a 16 px border from its
neighbours, is upscaled ×4 once and cut into its z16/z17 tiles. The viewer offers it as the
"Skarpare bild (AI)" checkbox, only where a self-test passes (WebGL2 with float render
targets; see below).

## The model

SPAN ×4 (48 features, 6 blocks, ~0.41 M parameters in its reparameterised form), fine-tuned
from Philip Hofmann's [4xNomosUni_span_multijpg](https://github.com/Phhofm/models/releases/tag/4xNomosUni_span_multijpg)
(CC BY 4.0) on Lantmäteriet's historical orthophotos of 1960 and 1975 (© Lantmäteriet,
CC BY 4.0) along the Västra Götaland coast. The orthophotos were degraded to look like our
own z15 tiles: the 1929–35 previews' measured blur and JPEG at ~3.5 m/px, resampled to the
tile grid at ~2.5 m/px, the renderer's tone curve and unsharp mask, WebP. Training aimed at
fidelity (smoothed targets, L1 + a little LPIPS, no GAN): it removes blur, ringing and
compression blocks but doesn't invent texture, so fine detail stays soft where the 1930s
photos have none. Hönö/Öckerö was held out for validation.

The training code and data stayed outside the repository (a scratch directory and
`~/.cache/hm-domain/`); only the exported weights are kept here.

## Exporting a checkpoint

`export.py` folds a spandrel-loadable SPAN ×4 (optionally with a fine-tuned state dict) into
the browser format, needs `torch`, `spandrel` and `numpy`:

```sh
python export.py 4xNomosUni_span_multijpg.safetensors finetuned.pth ../../assets/sr/sr.srw
```

Format `SRW1`, version 3 (little-endian): header, the eval-form convs as f16 with grey input
and output folded into the first and last layer, then a `TEST` block with 64 sample points of
the expected output for a generated test image. The browser runs that image through the same
path the map uses (upscale, cut the children, upload as textures) and compares on the GPU;
if any point is off by more than 6 grey levels, or the model or WebGL2 isn't usable, the
viewer leaves the AI off and logs why in the console. The viewer only accepts version 3.
