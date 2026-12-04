"""Print the adopted mixed Kerr coupling and its complex-distance uncertainty."""
from pathlib import Path

if __name__=="__main__":
    root=Path(__file__).resolve().parents[3]
    print((root/"couplings/mixed.csv").read_text(encoding="utf8").rstrip())
