#!/usr/bin/env python3
import re
import shutil
from pathlib import Path


ROOT = Path("/home/diy/lzx/InSituANN")
SRC_MD = ROOT / "software_testing/report_ppt.md"
OUT_DIR = ROOT / "software_testing/ppt_bundle"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figures_dir = OUT_DIR / "figures"
    figures_dir.mkdir(exist_ok=True)

    text = SRC_MD.read_text()
    image_paths = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)

    rewritten = text
    for rel in image_paths:
        src = (SRC_MD.parent / rel).resolve()
        dst = figures_dir / src.name
        shutil.copy2(src, dst)
        rewritten = rewritten.replace(rel, f"./figures/{src.name}")

    out_md = OUT_DIR / "report_ppt.md"
    out_md.write_text(rewritten)
    print(f"bundle_dir={OUT_DIR}")
    print(f"markdown={out_md}")
    for rel in image_paths:
        src = (SRC_MD.parent / rel).resolve()
        print(f"copied={figures_dir / src.name}")


if __name__ == "__main__":
    main()
