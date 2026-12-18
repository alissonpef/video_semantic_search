# Use headless OpenCV

## Context

Containerized video processing uses cv2 without a graphical toolkit.

## Decision

Resolve opencv-python-headless and override dependency declarations that would install both distributions.

## Consequences

The headless wheel provides the shared cv2 interface. Check dependency and import compatibility when video packages change.
