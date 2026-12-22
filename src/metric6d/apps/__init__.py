"""Installable CLI application modules for Metric6D (BOP evaluation & video demo)."""

from .eval_bop import evaluate, main as eval_bop_main
from .video_demo import build_parser as build_video_demo_parser, main as video_demo_main

__all__ = ["build_video_demo_parser", "eval_bop_main", "evaluate", "video_demo_main"]
