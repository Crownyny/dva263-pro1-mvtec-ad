"""Post-process the pandoc DOCX: add author line and a clean reference list.

Pandoc's LaTeX reader renders ``thebibliography`` as one long paragraph, which is
not acceptable in the Word deliverable. This script removes that paragraph and
appends the verified reference list as individual entries, and inserts the
author/institute under the title.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
DOCX = ROOT / "DVA263_PRO1_Group_3.docx"

AUTHORS = [
    ("Julian David Meneses Daza", "jma26004@student.mdu.se"),
    ("Carlos Mario Vivas Garcia", "cva25001@student.mdu.se"),
]
AFFILIATION = (
    "Division of Computer Science and Software Engineering, "
    "Mälardalen University, Västerås, Sweden"
)

REFERENCES = [
    "P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, “MVTec AD — A comprehensive real-world dataset for unsupervised anomaly detection,” in Proc. IEEE/CVF CVPR, 2019, pp. 9584–9592. doi:10.1109/CVPR.2019.00982.",
    "P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, and C. Steger, “The MVTec anomaly detection dataset: A comprehensive real-world dataset for unsupervised anomaly detection,” International Journal of Computer Vision, vol. 129, no. 4, pp. 1038–1059, 2021. doi:10.1007/s11263-020-01400-4.",
    "K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, “Towards total recall in industrial anomaly detection,” in Proc. IEEE/CVF CVPR, 2022, pp. 14298–14308. doi:10.1109/CVPR52688.2022.01392.",
    "T. Defard, A. Setkov, A. Loesch, and R. Audigier, “PaDiM: A patch distribution modeling framework for anomaly detection and localization,” in Pattern Recognition. ICPR International Workshops and Challenges, LNCS 12664, 2021, pp. 475–489. doi:10.1007/978-3-030-68799-1_35.",
    "D. Gudovskiy, S. Ishizaka, and K. Kozuka, “CFLOW-AD: Real-time unsupervised anomaly detection with localization via conditional normalizing flows,” in Proc. IEEE/CVF WACV, 2022, pp. 1819–1828. doi:10.1109/WACV51458.2022.00188.",
    "Z. Liu, Y. Zhou, X. Xu, and Z. Wang, “SimpleNet: A simple network for image anomaly detection and localization,” in Proc. IEEE/CVF CVPR, 2023, pp. 20402–20411. doi:10.1109/CVPR52729.2023.01954.",
    "K. Batzner, L. Heckler, and R. König, “EfficientAD: Accurate visual anomaly detection at millisecond-level latencies,” in Proc. IEEE/CVF WACV, 2024, pp. 127–137. doi:10.1109/WACV57701.2024.00020.",
    "T. Ojala, M. Pietikäinen, and T. Mäenpää, “Multiresolution gray-scale and rotation invariant texture classification with local binary patterns,” IEEE Trans. Pattern Analysis and Machine Intelligence, vol. 24, no. 7, pp. 971–987, 2002. doi:10.1109/TPAMI.2002.1017623.",
    "R. M. Haralick, K. Shanmugam, and I. Dinstein, “Textural features for image classification,” IEEE Trans. Systems, Man, and Cybernetics, vol. SMC-3, no. 6, pp. 610–621, 1973. doi:10.1109/TSMC.1973.4309314.",
    "S. Zagoruyko and N. Komodakis, “Wide residual networks,” in Proc. British Machine Vision Conference (BMVC), 2016, pp. 87.1–87.12. doi:10.5244/C.30.87.",
    "L. Breiman, “Random forests,” Machine Learning, vol. 45, no. 1, pp. 5–32, 2001. doi:10.1023/A:1010933404324.",
    "L. van der Maaten and G. Hinton, “Visualizing data using t-SNE,” Journal of Machine Learning Research, vol. 9, pp. 2579–2605, 2008.",
    "N. Dalal and B. Triggs, “Histograms of oriented gradients for human detection,” in Proc. IEEE CVPR, vol. 1, 2005, pp. 886–893. doi:10.1109/CVPR.2005.177.",
    "O. Sener and S. Savarese, “Active learning for convolutional neural networks: A core-set approach,” in Proc. ICLR, 2018.",
    "B. Schölkopf, J. C. Platt, J. Shawe-Taylor, A. J. Smola, and R. C. Williamson, “Estimating the support of a high-dimensional distribution,” Neural Computation, vol. 13, no. 7, pp. 1443–1471, 2001. doi:10.1162/089976601750264965.",
    "F. T. Liu, K. M. Ting, and Z.-H. Zhou, “Isolation forest,” in Proc. IEEE ICDM, 2008, pp. 413–422. doi:10.1109/ICDM.2008.17.",
    "D. Hendrycks and T. Dietterich, “Benchmarking neural network robustness to common corruptions and perturbations,” in Proc. ICLR, 2019.",
]


def _resolve_refs(doc, tex_path: Path) -> int:
    """Replace pandoc's unresolved ``[tab:label]`` / ``[fig:label]`` with numbers.

    Numbers are derived from the order of the float environments in the LaTeX
    source, which matches LaTeX's own table/figure numbering.
    """
    if not tex_path.exists():
        return 0
    tex = tex_path.read_text()
    # Labels inherit their kind from the closest preceding float or captionof.
    events = [
        (m.start(), "table" if "table" in m.group(0) else "figure")
        for m in re.finditer(r"\\begin\{(table\*?|figure\*?)\}|\\captionof\{table\}", tex)
    ]
    counters = {"table": 0, "figure": 0}
    mapping = {}
    for m in re.finditer(r"\\label\{((?:tab|fig):[^}]+)\}", tex):
        kind = None
        for pos, event_kind in events:
            if pos < m.start():
                kind = event_kind
            else:
                break
        if kind is None:
            continue
        counters[kind] += 1
        mapping[m.group(1)] = str(counters[kind])

    pattern = re.compile(r"\[((?:tab|fig):[^\]]+)\]")
    replaced = 0

    def sub(match):
        nonlocal replaced
        key = match.group(1)
        if key in mapping:
            replaced += 1
            return mapping[key]
        return match.group(0)

    # Pandoc may place the unresolved label inside a hyperlink, so walk every
    # text node of the document body instead of only paragraph-level runs.
    for node in doc.element.body.iter(qn("w:t")):
        if node.text and "[" in node.text:
            new = pattern.sub(sub, node.text)
            if new != node.text:
                node.text = new
    return replaced


def _insert_after(paragraph, text: str, bold: bool = False, italic: bool = False):
    new = paragraph.insert_paragraph_before(text)  # placeholder, moved below
    paragraph._p.addnext(new._p)
    new.alignment = WD_ALIGN_PARAGRAPH.CENTER
    new.runs[0].bold = bold
    new.runs[0].italic = italic
    return new


def main() -> int:
    if not DOCX.exists():
        print(f"missing {DOCX}", file=sys.stderr)
        return 1
    doc = Document(str(DOCX))
    paragraphs = doc.paragraphs

    # Insert the author block under the title if it is not already present.
    if paragraphs and paragraphs[0].style.name == "Title":
        head = paragraphs[:4]
        if not any(AUTHORS[0][0] in p.text for p in head):
            target = None
            for p in paragraphs[1:4]:
                if p.style.name == "Author" or not p.text.strip():
                    target = p
                    break
            names = " and ".join(name for name, _ in AUTHORS)
            emails = ", ".join(email for _, email in AUTHORS)
            if target is None:
                target = _insert_after(paragraphs[0], names)
            else:
                for run in list(target.runs):
                    run._element.getparent().remove(run._element)
                target.add_run(names)
                target.alignment = WD_ALIGN_PARAGRAPH.CENTER
            affiliation = _insert_after(target, AFFILIATION, italic=True)
            _insert_after(affiliation, emails, italic=True)

    # Resolve cross-references that pandoc leaves as "[tab:percat]" / "[fig:counts]".
    _resolve_refs(doc, ROOT / "DVA263_PRO1_Group_3.tex")

    # Remove the pandoc bibliography paragraph(s): they start with the entry count
    # ("12 ...") or with the first author after the Reproducibility section.
    cut = None
    for i, p in enumerate(doc.paragraphs):
        text = p.text.strip()
        first = text.split()[0] if text.split() else ""
        if first.isdigit() and "Bergmann" in text and "MVTec" in text:
            cut = i
            break
    if cut is not None:
        for p in doc.paragraphs[cut:]:
            p._element.getparent().remove(p._element)

    # Append a clean References section.
    heading = doc.add_paragraph("References")
    heading.style = doc.styles["Heading 1"]
    for i, ref in enumerate(REFERENCES, start=1):
        doc.add_paragraph(f"[{i}] {ref}")

    doc.save(str(DOCX))
    print(f"finalized {DOCX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
