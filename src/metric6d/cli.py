"""Console script entry points for Metric6D."""

from __future__ import annotations


def eval_bop_main(argv=None):
    from metric6d.apps.eval_bop import main

    return main(argv)


def video_demo_main(argv=None):
    from metric6d.apps.video_demo import main

    return main(argv)


def live_demo_main(argv=None):
    from metric6d.apps.live_demo import main

    return main(argv)
