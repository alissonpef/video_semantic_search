# Keep experiments out of runtime

## Context

Experiments need dataset-specific flags, optional weights and independent results.

## Decision

Put evaluations, training and benchmarks under their own subpackages and store inputs or outputs outside Git when large or restricted.

## Consequences

Production startup is independent of the experiment harness.
