# Ultralytics benchmark

This optional comparison runs in an independent environment. It pairs YOLO26n
detections with results from the application using overlap and timing metrics.
The main service neither imports this project nor locks its dependencies.

From this directory, use `uv run python bench_yolo26n.py --help` for inputs and
output options. The upstream [Ultralytics project](https://github.com/ultralytics/ultralytics)
and its model terms govern use and redistribution. The AGPL copy in
[`LICENSE`](LICENSE) applies to the covered upstream material. Review the
[upstream licensing terms](https://www.ultralytics.com/license) before using or
redistributing the baseline or its outputs.
