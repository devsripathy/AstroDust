"""Command-line interface for AstroDust-Spec."""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

from astrodust_spec.config import load_config
from astrodust_spec.evaluation.calibration import check_multiplicity_feasibility
from astrodust_spec.manifest import build_manifest, set_global_seed


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser for ``astrodust``."""
    parser = argparse.ArgumentParser(
        prog="astrodust",
        description="Calibrated, falsifiable infrared spectral analysis for PAHs, dust, and ices.",
    )
    parser.add_argument("--version", action="store_true", help="Print version and exit.")
    subparsers = parser.add_subparsers(dest="command")

    for cmd, help_text in (
        ("run", "Run full preprocessing, peak fitting, matching, and calibration."),
        ("match", "Match observed spectrum against a reference library."),
        ("robustness", "Run seeded robustness perturbation sweeps."),
        ("report", "Generate evaluation report and figures from saved run outputs."),
    ):
        sub = subparsers.add_parser(cmd, help=help_text)
        sub.add_argument(
            "--config",
            required=True,
            type=Path,
            help="Path to YAML configuration file.",
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.version:
        from astrodust_spec import __version__

        print(f"astrodust-spec {__version__}")
        return 0

    if args.command is None:
        parser.print_help()
        return 0

    cfg = load_config(args.config)
    set_global_seed(cfg.seed)
    n_null_cfg = int(cfg.calibration.get("n_null", 2000))
    n_refs_cfg = int(cfg.calibration.get("n_references", 6))
    fdr_method_cfg = str(cfg.calibration.get("fdr_method", "by"))
    fdr_alpha_cfg = float(cfg.calibration.get("fdr_alpha", 0.05))
    if fdr_method_cfg in ("by", "bh"):
        feas = check_multiplicity_feasibility(
            n_refs_cfg,
            n_null_cfg,
            fdr_method=fdr_method_cfg,  # type: ignore[arg-type]
            alpha=fdr_alpha_cfg,
        )
        if not feas.is_feasible and feas.warning_message:
            warnings.warn(feas.warning_message, UserWarning, stacklevel=1)
            print(f"[astrodust][warning] {feas.warning_message}", file=sys.stderr)

    out_dir = Path(cfg.outputs.get("dir", "outputs"))
    if cfg.outputs.get("save_manifest", True):
        manifest = build_manifest(
            config_dict=cfg.to_dict(),
            seed=cfg.seed,
            notes=f"command={args.command}",
        )
        manifest.save_json(out_dir / "manifest.json")

    print(
        f"[astrodust] command={args.command} regime={cfg.regime} "
        f"spectral_kind={cfg.spectral_kind} seed={cfg.seed} (stage scaffold)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
