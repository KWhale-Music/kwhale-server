# Vendored GigaAM SSL package

Source: https://github.com/salute-developers/GigaAM
Commit: `323ca6982c2238f9a7dd728e769dce09e1bcb908`
License: MIT (see `gigaam/LICENSE.txt`).

Vendored verbatim (`gigaam/` package only) to pin exact encoder semantics and avoid
upstream pin overrides on `onnx`/`onnxruntime` used by other pipelines.
Weights (`multilingual_v2_ssl.ckpt`, MD5 `ea8a54fb545b2e0f89a7f23dd9bcd807`) are downloaded
or pre-seeded separately into `REPLACEMENT_CACHE_DIR/models/gigaam/`.
