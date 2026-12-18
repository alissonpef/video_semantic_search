# Isolate the GPU worker

## Context

ASR and visual models use distinct CUDA libraries. Serving requests on the GPU adds contention.

## Decision

Run the API on CPU and make GPU acceleration a worker-only profile. Use RF-DETR Nano and ByteTrack for tracking.

## Consequences

The GPU host requires explicit qualification before performance results are comparable.
