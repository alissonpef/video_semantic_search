# Separate CPU and GPU image dependencies

## Context

The API and CPU worker do not need the CUDA runtime shipped by the default Torch wheels.

## Decision

Use CPU wheels at locked Torch and TorchVision versions for CPU images. Keep the lock-selected CUDA artifacts in the GPU image.

## Consequences

The GPU worker needs a compatible NVIDIA driver and CUDA libraries for ASR.
