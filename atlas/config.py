import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> dict:
    cfg = tomllib.loads((ROOT / "configs" / f"{name}.toml").read_text())
    cfg["plans_cfg"] = tomllib.loads((ROOT / "configs" / "plans.toml").read_text())
    cfg["dir"] = ROOT / "artifacts" / cfg["name"]
    cfg["dir"].mkdir(parents=True, exist_ok=True)
    return cfg
