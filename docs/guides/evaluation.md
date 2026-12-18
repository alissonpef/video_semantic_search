# Evaluation and data

Start with the small tracked manifests in `configs/eval/golden/`. Put source
media in `data/raw/` and generated reports in `runs/`. The supplied manifests are
templates for an authorized corpus. Baseline quality metrics require a populated
corpus, and the validator checks the expected split and composition.

```bash
uv run python -m ctrlf.eval.validate configs/eval/golden/golden_v1.jsonl --videos configs/eval/golden/videos.csv
uv run poe eval golden --split test --modes visual,speech,hybrid
uv run poe eval chapters --gt configs/eval/golden/chapters_gt.jsonl
uv run poe eval identify --gt data/eval/crops_gt.jsonl
```

Use a stable `video_key`, source and license for every video. Record SHA-256
digests of locally supplied media. Query annotations each contain a query,
language and one or more relevant spans with a video key, start and end.
For parallel Portuguese/English evaluation use paired examples with identical
ground truth. Chapter annotations contain `video_key` and `boundaries_s`.
Identify ground truth uses `video_key`, `t`, normalized `x` and `y`, and
`label_pt`. Optional aliases count as matches.

For Pexels, configure `PEXELS_API_KEY` and use
`uv run ctrlf data download-pexels --manifest configs/eval/golden/videos.csv --out data/raw`.
Follow the [Pexels license](https://www.pexels.com/license/) and keep raw downloads
out of the repository. Prefer your own or explicitly licensed recordings.

QVHighlights is optional. Obtain annotation data and source videos from the
upstream project and keep them under `data/qvh/`. Use
`uv run poe eval qvh --help` for dataset selection and the small tracked list of IDs
under `configs/eval/qvh/`. Respect the annotation license and any rights reserved
in the source videos. Treat noncommercial and research-only data, including
MOT17 and Charades-STA, according to their upstream terms.

The Ultralytics comparison is isolated under `third_party/ultralytics/`. Check
its licensing and the intended distribution before running or releasing derived material.

## Demo media

[City Pedestrians](../../tests/fixtures/city-pedestrians.mp4) is an eight-second excerpt of Coverr’s [Big City Life](https://commons.wikimedia.org/wiki/File:Big_City_Life.webm), made available under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The excerpt starts two seconds into the original and is encoded as a silent H.264 MP4 at 720 × 406 and 24 fps. Use it to explore visual search, tracking, and playback. The generated color-scene fixture still drives deterministic search and timing assertions.

Fixture SHA-256: `6b0cdba33879c26bb26daeb50e9d90afd547c525729d580a176e607f3d66e535`.

