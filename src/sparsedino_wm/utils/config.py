"""Hydra configuration loading and Python 3.14 argparse compatibility helpers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig


def patch_hydra_argparse() -> None:
    """Work around Hydra 1.3.x LazyCompletionHelp incompatibility with Python 3.14 argparse."""
    parser_cls: Any = argparse.ArgumentParser
    orig_check_help = getattr(parser_cls, "_check_help", None)
    if orig_check_help is not None and not getattr(orig_check_help, "_patched_for_hydra", False):
        def _safe_check_help(self: argparse.ArgumentParser, action: argparse.Action) -> None:
            if action.help is not None and not isinstance(action.help, str):
                return
            orig_check_help(self, action)

        safe_check: Any = _safe_check_help
        safe_check._patched_for_hydra = True
        parser_cls._check_help = safe_check

    formatter_cls: Any = argparse.HelpFormatter
    orig_get_help = getattr(formatter_cls, "_get_help_string", None)
    if orig_get_help is not None and not getattr(orig_get_help, "_patched_for_hydra", False):
        def _safe_get_help(self: argparse.HelpFormatter, action: argparse.Action) -> str:
            if action.help is not None and not isinstance(action.help, str):
                return repr(action.help)
            return str(orig_get_help(self, action))

        safe_get: Any = _safe_get_help
        safe_get._patched_for_hydra = True
        formatter_cls._get_help_string = safe_get


def default_config_dir() -> Path:
    """Return the repository's default Hydra configs directory."""
    return Path(__file__).resolve().parents[3] / "configs"


def load_config(
    overrides: list[str] | None = None,
    config_name: str = "config",
    config_dir: Path | str | None = None,
) -> DictConfig:
    """Programmatically compose a Hydra DictConfig with optional CLI-style overrides."""
    resolved_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    with initialize_config_dir(version_base=None, config_dir=str(resolved_dir)):
        return compose(config_name=config_name, overrides=overrides or [])
