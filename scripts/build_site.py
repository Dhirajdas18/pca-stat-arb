"""Build site/index.html from the committed derived data in docs/data."""

import json
from pathlib import Path

from psa.site import build_html


def main() -> None:
    d = {"universe": json.loads(Path("docs/data/universe.json").read_text()),
         "pca": json.loads(Path("docs/data/pca.json").read_text()),
         "ou": json.loads(Path("docs/data/ou.json").read_text()),
         "book": json.loads(Path("docs/data/book.json").read_text()),
         "costs": json.loads(Path("docs/data/costs.json").read_text()),
         "search": json.loads(Path("docs/data/search.json").read_text())}
    out = Path("site/index.html")
    out.parent.mkdir(exist_ok=True)
    out.write_text(build_html(d), encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
