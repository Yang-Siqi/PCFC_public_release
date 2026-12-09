"""Run configuration for the pcfc package (stdlib only)."""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, fields
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROI_ORDER = PKG_ROOT / "atlas" / "roi_order_schaefer100.csv"


@dataclass
class Config:
    run_name: str
    inputs_npz: Path                      # FC (n,p,p) + sub_* phenotype keys
    metadata_csv: Path                    # one row per participant: SUB_ID, group, site, age, sex_code, mean_FD (+ release column)
    roi_variance_npz: Path | None = None  # optional: SUB_ID, relative_roi_variance, numerical_rank (M1 read-out)
    roi_order_csv: Path = DEFAULT_ROI_ORDER
    release_column: str | None = "dataset"
    release_labels: list[str] | None = None
    n_workers: int = 8
    out_root: Path = PKG_ROOT
    n_boot: int = 2000
    boot_seed: int = 20261027

    @property
    def results_dir(self) -> Path:
        return Path(self.out_root) / "results" / self.run_name

    @property
    def private_dir(self) -> Path:
        return Path(self.out_root) / "data" / "private" / self.run_name

    @property
    def tables_dir(self) -> Path:
        return self.results_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    @property
    def logs_dir(self) -> Path:
        return self.results_dir / "logs"

    @property
    def previous_dir(self) -> Path:
        """Drawn-value tables of earlier figure versions that some figure scripts cross-check against."""
        return self.figures_dir

    def ensure_dirs(self) -> None:
        for d in (self.results_dir, self.tables_dir, self.figures_dir, self.logs_dir,
                  self.private_dir, self.private_dir / "units", self.private_dir / "loso",
                  self.private_dir / "reproducibility"):
            d.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f.name] = str(v) if isinstance(v, Path) else v
        for p in ("results_dir", "private_dir", "tables_dir", "figures_dir", "logs_dir"):
            out[p] = str(getattr(self, p))
        return out


_PATH_KEYS = ("inputs_npz", "metadata_csv", "roi_variance_npz", "roi_order_csv", "out_root")
_REQUIRED = ("run_name", "inputs_npz", "metadata_csv")


def _resolve(value, base: Path) -> Path:
    p = Path(os.path.expanduser(str(value)))
    return p if p.is_absolute() else (base / p).resolve()


def load_config(path: str | Path) -> Config:
    """Read a json config; fill defaults, resolve relative paths against the json's folder,
    expand '~', validate that the required input files exist."""
    path = Path(os.path.expanduser(str(path))).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    base = path.parent
    known = {f.name for f in fields(Config)}
    for k in raw:
        if k not in known:
            warnings.warn(f"config {path.name}: unknown key '{k}' ignored", stacklevel=2)
    for k in _REQUIRED:
        if raw.get(k) in (None, ""):
            raise ValueError(f"config {path.name}: required key '{k}' is missing or null")
    kw = {k: v for k, v in raw.items() if k in known}
    for k in _PATH_KEYS:
        if kw.get(k) is None:
            kw.pop(k, None)          # null -> dataclass default
        else:
            kw[k] = _resolve(kw[k], base)
    if "release_column" in raw and raw["release_column"] in (None, ""):
        kw["release_column"] = None  # explicit null disables cross-release stages
    if raw.get("release_labels") is not None:
        kw["release_labels"] = [str(x) for x in raw["release_labels"]]
    if raw.get("roi_variance_npz") is None:
        kw["roi_variance_npz"] = None
    cfg = Config(**kw)
    for k in ("inputs_npz", "metadata_csv", "roi_order_csv"):
        if not Path(getattr(cfg, k)).is_file():
            raise FileNotFoundError(f"config key '{k}': file not found: {getattr(cfg, k)}")
    if cfg.roi_variance_npz is not None and not Path(cfg.roi_variance_npz).is_file():
        raise FileNotFoundError(f"config key 'roi_variance_npz': file not found: {cfg.roi_variance_npz}")
    return cfg


@dataclass
class FiguresConfig(Config):
    """Configuration of the figure scripts (Figs. 1-3): the group-level tables are read from figures/data, outputs
    go to figures/out/<figure>.  No participant-level input is needed or opened."""
    data_root: Path = PKG_ROOT / "figures" / "data"
    out_dir: Path = PKG_ROOT / "figures" / "out"
    figure: str = "fig"

    @property
    def results_dir(self) -> Path:
        return Path(self.out_dir)

    @property
    def tables_dir(self) -> Path:
        return Path(self.data_root)

    @property
    def figures_dir(self) -> Path:
        return Path(self.out_dir) / self.figure

    @property
    def logs_dir(self) -> Path:
        return Path(self.out_dir) / "logs"

    @property
    def private_dir(self) -> Path:
        return Path(self.out_dir) / "_no_participant_data"

    @property
    def previous_dir(self) -> Path:
        return Path(self.data_root) / "previous_drawn"

    def ensure_dirs(self) -> None:
        for d in (self.figures_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)


def figures_config(figure: str) -> FiguresConfig:
    """Config for redrawing a figure from the shipped group-level tables (figures/data)."""
    cfg = FiguresConfig(run_name="abide1392", inputs_npz=Path("not_used"), metadata_csv=Path("not_used"),
                        release_labels=["ABIDE_I", "ABIDE_II"], figure=figure)
    cfg.ensure_dirs()
    return cfg
