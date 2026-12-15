"""The research engine: one video in, football data out (``docs/plans/ACTIVE.md``).

Stages turn a continuous video into the versioned tables of ``bfcv.engine.schema``,
shot by shot. ``bfcv.engine.run`` runs them with a content-addressed cache per stage and
records provenance in ``run.json``. Entry point: ``python -m bfcv.engine run <config>``.

The core modules here (``schema``, ``run``, ``__main__``) import with core dependencies
only; stages that need an optional package import it lazily (``docs/decisions.md``, D2).
"""
