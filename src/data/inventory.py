"""Inventario de adquisiciones: recorre el árbol, parsea (ChSp, OSNR, song)
y produce un DataFrame reproducible con la etiqueta geométrica."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

# --- parseo de nombres de archivo ---
# Ej: "song1_29.05dB_0km_0dBm.parquet" -> song="song1", osnr=29.05
#     "16QAM_3x16GBd_consY23dB.csv" -> osnr=23.0
_OSNR_RE = re.compile(r"(?:consY|_)(?P<osnr>[\d.]+)dB")

def _parse_osnr(fname: str) -> float | None:
    m = _OSNR_RE.search(fname)
    return float(m.group("osnr")) if m else None

def _parse_song(fname: str) -> str:
    """Extrae el identificador de adquisición songN (ej. song1, song2)."""
    parts = fname.split("_")
    if parts and parts[0].startswith("song"):
        return parts[0]
    return "song1"

def _parse_chsp_from_dir(dirname: str) -> float | str:
    """'16GHz'->16.0, '15p5GHz'->15.5, '28p5GHz'->28.5, 'single_ch'->'single'."""
    if dirname == "single_ch":
        return "single"
    m = re.match(r"(?P<val>[\dp]+)GHz$", dirname)
    if not m:
        return dirname  # directorio raro, se conserva como string
    return float(m.group("val").replace("p", "."))

def _label_geometrica(chsp, boundary: float) -> int | None:
    """z=1 traslape (ChSp < B_nom), z=0 sin traslape (ChSp > B_nom).
    None si es ambiguo o control sin canal adyacente."""
    if not isinstance(chsp, (float, int)):
        return None
    chsp_f = float(chsp)
    if abs(chsp_f - boundary) < 1e-6:
        return None  # frontera exacta: no se etiqueta duro
    return 1 if chsp_f < boundary else 0

@dataclass
class InventoryConfig:
    root: Path
    boundary_ghz: float
    focus_chsp: list[float]
    ambiguous_dirs: list[str]
    control_dirs: list[str]
    ignore_files: list[str]
    scenarios: list[str]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "InventoryConfig":
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["data"]
        
        # Estrategia de búsqueda robusta para encontrar la carpeta real de datos
        candidates = [
            Path(cfg.get("root", "")),
            Path(cfg.get("fallback_root", "")),
            path.parent / cfg.get("root", ""),
            path.parent / cfg.get("fallback_root", ""),
            Path(r"C:\Users\hcolo\Desktop\Sistemas bajo incetidumbre\Proyecto final\Código proyecto final\raw_data\raw_data"),
            Path(r"../../Código proyecto final/raw_data/raw_data").resolve(),
            Path("data/raw/raw_data").resolve(),
        ]
        
        raw_root = None
        for cand in candidates:
            if cand and cand.exists():
                raw_root = cand.resolve()
                break
                
        if raw_root is None:
            raw_root = Path(cfg.get("root", ""))

        return cls(
            root=raw_root,
            boundary_ghz=float(cfg["boundary_ghz"]),
            focus_chsp=[float(x) for x in cfg.get("focus_chsp", [])],
            ambiguous_dirs=list(cfg.get("ambiguous_dirs", [])),
            control_dirs=list(cfg.get("control_dirs", [])),
            ignore_files=list(cfg.get("ignore_files", [])),
            scenarios=list(cfg.get("scenarios", [])),
        )

def build_inventory(cfg: InventoryConfig) -> pd.DataFrame:
    rows = []
    root = cfg.root
    if not root.exists():
        raise FileNotFoundError(f"No existe root del dataset: {root}")

    paths = sorted([*root.rglob("*.csv"), *root.rglob("*.parquet")])
    for csv_path in paths:
        rel = csv_path.relative_to(root)
        parts = rel.parts
        # Formato esperado: escenario/ChSp/archivo.parquet (len >= 3)
        scenario = parts[0] if len(parts) >= 3 else ""
        if cfg.scenarios and scenario not in cfg.scenarios:
            continue
        chsp_dir = parts[-2] if len(parts) >= 2 else "__root__"

        if csv_path.name in cfg.ignore_files:
            continue

        chsp = _parse_chsp_from_dir(chsp_dir)
        osnr = _parse_osnr(csv_path.name)
        song = _parse_song(csv_path.name)

        is_ambiguous = chsp_dir in cfg.ambiguous_dirs
        is_control = chsp_dir in cfg.control_dirs or chsp == "single"

        label = None
        if not is_ambiguous and not is_control:
            label = _label_geometrica(chsp, cfg.boundary_ghz)

        rows.append({
            "capture_id": rel.as_posix().rsplit(".", 1)[0],
            "scenario": scenario,
            "song": song,
            "chsp_ghz": chsp,
            "chsp_dir": chsp_dir,
            "osnr_db": osnr,
            "path": str(csv_path.resolve()),
            "is_ambiguous": is_ambiguous,
            "is_control": is_control,
            "label_geometrica": label,  # 1=traslape, 0=sin, None=ambiguo/control
        })

    df = pd.DataFrame(rows).sort_values(["chsp_dir", "osnr_db", "song"]).reset_index(drop=True)
    return df

def filter_balanced_dataset(inv: pd.DataFrame, focus_chsp: list[float] | None = None,
                            required_songs: list[str] | None = None) -> pd.DataFrame:
    """Filtra únicamente las condiciones físicas (ChSp, OSNR) compartidas por todas las canciones requeridas.
    Garantiza cobertura perfecta sin desbalances ni datos faltantes entre train/val/test."""
    required_songs = required_songs or ["song1", "song2", "song3", "song4"]
    
    sub = inv[inv["label_geometrica"].notna()].copy()
    if focus_chsp:
        sub = sub[sub["chsp_ghz"].isin(focus_chsp)].copy()
        
    condition_sets = {
        s: set(zip(sub.loc[sub["song"].eq(s), "chsp_ghz"].astype(float),
                   sub.loc[sub["song"].eq(s), "osnr_db"].astype(float).round(2)))
        for s in required_songs
    }
    
    common_conditions = set.intersection(*condition_sets.values())
    
    balanced = sub[
        sub.apply(lambda r: (float(r["chsp_ghz"]), round(float(r["osnr_db"]), 2)) in common_conditions, axis=1)
    ].copy().sort_values(["chsp_ghz", "osnr_db", "song"]).reset_index(drop=True)
    
    return balanced

def summarize(df: pd.DataFrame) -> str:
    lines = []
    lines.append(f"Total adquisiciones: {len(df)}")
    lines.append(f"  con etiqueta dura (z=0/1): {df['label_geometrica'].notna().sum()}")
    lines.append(f"  ambiguas (frontera):       {df['is_ambiguous'].sum()}")
    lines.append(f"  control sin interferencia: {df['is_control'].sum()}")
    lines.append("")
    lines.append("Por directorio (ChSp):")
    for d, g in df.groupby("chsp_dir", sort=False):
        zs = g["label_geometrica"].dropna().unique().tolist()
        songs = sorted(g["song"].unique().tolist())
        lines.append(f"  {d:12s} n={len(g):2d}  OSNR=[{g['osnr_db'].min()}..{g['osnr_db'].max()}]  z={zs}  songs={songs}")
    return "\n".join(lines)
