"""Check small contrasts and rounding boundaries against integer identity counts."""
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def f1(errors, edits, hits):
    return Fraction(2 * hits, errors + edits)


def check():
    # Hospital S; Movies O and W (seeds 0, 1, 2); Beers W whole-table
    # runs. Inputs: p2/*/summary.identity and e5/*/counts.identity, respectively.
    detection, repair = (f1(219, 132, n) for n in (129, 28))
    original = f1(379, 24, 1)
    gaps = [original - f1(379, n, r) for n, r in [(123, 0), (82, 0), (78, 2)]]
    baran = sum(f1(127, n, r) for n, r in [(126, 126), (115, 104), (122, 122)]) / 3
    expected = []

    def cell(table, row, column, value):
        lines = (ROOT / "tables" / (table + ".tex")).read_text().splitlines()
        matches = [line for line in lines if line.strip().startswith(row + " &")]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous row: {table} / {row}")
        got = matches[0].strip().removesuffix(r"\\").split("&")[column].strip()
        if got != value:
            expected.append(f"{table} / {row} / {column}: {got} -> {value}")

    cell("detection", "DeepSeek", 3, f"{float(detection):.2f}/{float(repair):.2f}".replace("0.", "."))
    cell("decomposition", "Qwen2.5-7B", 8, f"{float(original):.3f}")
    cell("decomposition", "Qwen2.5-7B", 13, f"{float(gaps[0]):+.3f}")
    cell("repair_contrast_rows", "Qwen2.5-7B", 1, f"{float(gaps[0]):+.3f}")
    cell("seeds", "Qwen-7B", 5, f"${float(min(gaps)):+.3f}$ to ${float(max(gaps)):+.3f}$")
    for table, label in [("aligned", r"\quad Baran, whole table")]:
        rows = [line.split("&") for line in (ROOT / "tables" / (table + ".tex")).read_text().splitlines()
                if line.strip().startswith(label + " &")]
        if len(rows) != 3 or rows[-1][3].strip() != f"{float(baran):.2f}":
            expected.append(f"{table} / Beers W: expected {float(baran):.2f}")
    if expected:
        raise ValueError("\n".join(expected))
    print("Identity counts: Hospital detection and repair, Movies scores and seed range, Beers mean OK")


if __name__ == "__main__":
    check()
