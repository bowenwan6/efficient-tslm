#!/usr/bin/env python
"""Write the README badges as static SVG files in assets/badges.

    python scripts/make_badges.py

A badge service renders a new badge on its first request, which can take longer than GitHub's
image proxy waits, so the README loads its badges from the repository instead. Each badge is
drawn once by shields.io (flat style). Its logo, an embedded image in the shields.io file, is
replaced by the same logo as vector paths, so the saved SVG contains no embedded images.
"""

from __future__ import annotations

import base64
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "badges"
SHIELDS = "https://img.shields.io/badge/"
# 1x1 transparent PNG: makes shields.io leave room for a logo that is filled in afterwards.
PLACEHOLDER = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="

# Main shapes of assets/logo_square.svg in sgl-project/sglang (Apache-2.0). The code symbol
# inside the box is a raster image there and is under 2 px at badge size, so it is left out.
SGLANG_LOGO = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="763 908 556 639">'
    '<g stroke="#A5300F" stroke-width="20.625" stroke-miterlimit="8" fill-rule="evenodd">'
    '<path fill="none" d="M1226.19 1083.5C1226.19 1171.04 1122.85 1258.59 1019.5 1258.59"/>'
    '<path fill="none" d="M938.5 1204.5C1005.83 1204.5 1073.15 1305.05 1073.15 1405.6"/>'
    '<path fill="#FADDCD" d="M773.5 1204C773.5 1158.44 810.436 1121.5 856 1121.5 901.563 1121.5 '
    "938.5 1158.44 938.5 1204 938.5 1249.56 901.563 1286.5 856 1286.5 810.436 1286.5 773.5 "
    '1249.56 773.5 1204Z"/>'
    '<path fill="#FADDCD" d="M1143.5 1001C1143.5 955.437 1180.44 918.5 1226 918.5 1271.56 918.5 '
    "1308.5 955.437 1308.5 1001 1308.5 1046.56 1271.56 1083.5 1226 1083.5 1180.44 1083.5 1143.5 "
    '1046.56 1143.5 1001Z"/>'
    '<path fill="#FADDCD" d="M980.5 1427.33C980.5 1415.28 990.275 1405.5 1002.33 1405.5L1143.67 '
    "1405.5C1155.72 1405.5 1165.5 1415.28 1165.5 1427.33L1165.5 1514.67C1165.5 1526.72 1155.72 "
    '1536.5 1143.67 1536.5L1002.33 1536.5C990.275 1536.5 980.5 1526.72 980.5 1514.67Z"/>'
    "</g></svg>"
)

# file name: (label, message, color, simple-icons logo or None, logo color or None)
BADGES = {
    "python": ("python", "3.10+", "3776AB", "python", "white"),
    "pytorch": ("PyTorch", "2.9", "EE4C2C", "pytorch", "white"),
    "transformers": ("Transformers", "4.57", "FFD21E", "huggingface", "FFD21E"),
    "sglang": ("SGLang", "serving", "D55816", "sglang", None),
    "wandb": ("W&B", "dashboards", "FFBE00", "weightsandbiases", "FFBE00"),
    "status": ("status", "complete", "2E7D32", None, None),
}


def _part(text: str) -> str:
    """Escape one part of a shields.io static-badge path."""
    return urllib.parse.quote(text.replace("-", "--").replace("_", "__"), safe="")


def _fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "efficient-tslm-badges"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode()


def _inline_logo(svg: str, logo_svg: str) -> str:
    """Replace the badge's embedded logo image by `logo_svg`, placed in the same box."""
    image = re.search(r'<image x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"[^>]*/>', svg)
    if image is None:
        raise ValueError("no logo image in the shields.io badge")
    x, y, w, h = image.groups()
    logo = re.sub(r"<title>.*?</title>", "", logo_svg)
    logo = logo.replace("<svg ", f'<svg x="{x}" y="{y}" width="{w}" height="{h}" ', 1)
    return svg[: image.start()] + logo + svg[image.end() :]


def badge(label: str, message: str, color: str, logo: str | None, logo_color: str | None) -> str:
    url = f"{SHIELDS}{_part(label)}-{_part(message)}-{color}"
    if logo == "sglang":
        url += "?logo=" + urllib.parse.quote(PLACEHOLDER, safe="")
    elif logo:
        url += f"?logo={logo}&logoColor={logo_color}"
    svg = _fetch(url)
    if logo == "sglang":
        svg = _inline_logo(svg, SGLANG_LOGO)
    elif logo:
        embedded = re.search(r'href="data:image/svg\+xml;base64,([^"]+)"', svg)
        if embedded is None:
            raise ValueError(f"shields.io returned no {logo} logo")
        svg = _inline_logo(svg, base64.b64decode(embedded.group(1)).decode())
    if "<image" in svg or "data:" in svg:
        raise ValueError(f"{label}: the badge still contains an embedded image")
    return svg


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in BADGES.items():
        path = OUT / f"{name}.svg"
        path.write_text(badge(*spec))
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
