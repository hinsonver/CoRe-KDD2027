"""Project the reported contrasts without subtracting rounded scores or refitting tests."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / "tables"


def rows(name, count):
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    models = {}
    for line in lines:
        if not line.strip().startswith(("DeepSeek-", "Qwen", "GLM-", "GPT-", "Llama-")):
            continue
        fields = [c.strip() for c in line.strip().removesuffix(r"\\").split("&")]
        assert len(fields) == count and fields[0] not in models
        models[fields[0]] = fields[1:]
    assert len(models) == 8
    return models


def project():
    full, beers = rows("decomposition.tex", 14), rows("beers.tex", 7)
    assert list(full) == list(beers)
    cells = "\n".join(" & ".join([model, vals[12], vals[11], vals[6], vals[5], beers[model][4]]) + r" \\"
                      for model, vals in full.items())
    return "\\newcommand{\\CoReContrastRows}{%\n" + cells + "%\n}\n"


if __name__ == "__main__":
    target = ROOT / "repair_contrast_rows.tex"
    if sys.argv[1:] == ["--check"]:
        assert target.read_text(encoding="utf-8") == project(), "stale table projection"
    elif sys.argv[1:]:
        raise SystemExit("usage: repair_contrasts.py [--check]")
    else:
        target.write_text(project(), encoding="utf-8")
