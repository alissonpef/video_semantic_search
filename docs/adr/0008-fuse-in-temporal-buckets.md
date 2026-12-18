# Fuse retrieval in temporal buckets

## Context

A speech window can overlap multiple video frames and adjacent scenes.

## Decision

Bucket visual, semantic speech and lexical matches by timestamp before applying reciprocal rank fusion and suppression.

## Consequences

The bucket size changes recall and duplicate results. Evaluate the trade-off on held-out videos.
