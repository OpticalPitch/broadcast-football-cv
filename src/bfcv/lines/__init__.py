"""Pitch line segmentation for live calibration (L1 calibration round, Project 1 plan).

Own code in place of TVCalib's segmenter ``train_59.pt`` and the ``sn_segmentation`` point
extraction, both of which block the product path (``docs/licensing.md``): a renderer of
synthetic broadcast frames with their line masks, the segmenter behind
``bfcv.interfaces.LineSegmenter``, and the extraction of line points from a mask. TVCalib's
MIT optimiser turns the points into a camera, in its own environment.
"""
