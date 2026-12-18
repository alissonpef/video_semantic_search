# SigLIP ONNX on CPU

The existing synthetic benchmark compared Torch and ONNX Runtime on 64 frames.
It recorded cosine parity of 1.000000 and a CPU speedup between 1.15? and 1.26?,
below the 1.30? acceptance target. These synthetic results do not measure
quality on a real video library.

Reproduce the comparison with `uv run ctrlf models export --model siglip2`
and `uv run poe bench index --stage visual_embed --runtime torch,onnx`.
Record hardware, package versions, model revision, warm-up and batch size with
new measurements.
