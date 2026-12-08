"""Build the IEEE report from the authoritative LaTeX source.

Pipeline:
    DVA263_PRO1_Group_XX.tex --(tectonic)--> .pdf
    DVA263_PRO1_Group_XX.tex --(pandoc)----> .docx --(finalize_docx.py)--> .docx

Run: python report/build_report.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parent
TEX = ROOT / "DVA263_PRO1_Group_XX.tex"
PDF = ROOT / "DVA263_PRO1_Group_XX.pdf"
DOCX = ROOT / "DVA263_PRO1_Group_XX.docx"


def main() -> int:
    if not TEX.exists():
        print(f"missing source: {TEX}", file=sys.stderr)
        return 1
    os.chdir(ROOT)

    tectonic = shutil.which("tectonic")
    if not tectonic:
        print("tectonic not found", file=sys.stderr)
        return 2
    result = subprocess.run([tectonic, "-X", "compile", TEX.name], capture_output=True, text=True)
    if result.returncode != 0 or not PDF.exists():
        print(result.stdout, result.stderr, file=sys.stderr)
        return 3

    resource_path = os.pathsep.join([
        ".",
        "../results/eda/figures",
        "..",
        "../results/full15",
        "../results/phase3",
    ])
    pypandoc.convert_file(
        str(TEX), "docx", outputfile=str(DOCX),
        extra_args=["--from=latex", f"--resource-path={resource_path}"],
    )
    subprocess.run([sys.executable, str(ROOT / "finalize_docx.py")], check=True)

    print("wrote:")
    for path in (TEX, PDF, DOCX):
        print(f"  {path}  ({path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
