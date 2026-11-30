"""Occlusion attribution: which parts of a spectrum, light curve or image each model relies on.

For every object we hide one window of the observation at a time (a wavelength range, a stretch
of nights in one band, or a square of sky), let every model see the occluded copy in its own
format (AstroBridge: raw arrays through its frozen encoders; baselines: the same rendered plot or
text table the paper's evaluation used), and measure how much the model's answer moves. A window
whose removal changes the answer a lot is one the model was using.

Modules, in pipeline order:

- `observations` loads the paper's held-out benchmarks into plain numpy observations.
- `occlusion` builds each modality's windows and the perturbation that hides one window.
- `views` turns an observation into what a given model actually consumes.
- `scorers` loads a model and scores fixed answer continuations (torch; imported lazily).
- `runner` hides every window of an object, scores all copies in batches, and records the result.
- `aggregate` aligns objects on a common axis (rest-frame wavelength, days from peak, image grid).
- `plots` draws the heatmaps, per-object examples and summaries.
- `synthetic` builds toy observations and planted-signal scorers for the tests and the CPU demo.

Everything except `scorers` (and the AstroBridge input builder in `views`) is numpy/pandas only, so
the full pipeline can be exercised on a CPU with the planted-signal scorers. See README.md in this
folder for the method, the commands and how to read the figures.
"""
