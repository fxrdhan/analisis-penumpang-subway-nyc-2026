"""Two-pass build of the Tubes 2 formal report (DOCX + PDF):
Pass 1 compiles DOCX -> LibreOffice PDF to discover exact page numbers for every heading.
Pass 2 regenerates DOCX -> LibreOffice PDF with accurate TOC page numbers & internal links,
then verifies zero page drift and zero split tables across pages.
"""
import json
import os
import re
import subprocess
from pathlib import Path

from pypdf import PdfReader

ROOT = Path("/Users/macbook/Documents/DSA-MTA/tubes2")
BUILDER = ROOT / "scripts/build_report_tubes2.js"
NODE_MODULES = "/Users/macbook/Documents/DSA-MTA/build/report/node_modules"
META = ROOT / "results/ingestion_meta.json"
RESULTS = ROOT / "results/modeling_results.json"
FIGS = ROOT / "results/figures"
OUT_DIR = ROOT / "laporan"
RENDER = Path("/tmp/tubes2_report_render")
RENDER.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAME = "Laporan_Tugas_Besar_UAS_Pemodelan_Penumpang_Subway_NYC_2026"
ENV = {**os.environ, "NODE_PATH": NODE_MODULES}


def build(docx: Path, toc_pages: Path | None = None) -> Path:
    cmd = ["node", str(BUILDER), str(META), str(RESULTS), str(FIGS), str(docx), str(RENDER)]
    if toc_pages:
        cmd.append(str(toc_pages))
    proc = subprocess.run(cmd, env=ENV, capture_output=True, text=True)
    if proc.returncode != 0:
        print("NODE ERROR:\n", proc.stdout, proc.stderr)
        raise SystemExit(1)
    proc_pdf = subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(docx.parent), str(docx)],
        capture_output=True, text=True,
    )
    if proc_pdf.returncode != 0:
        print("SOFFICE ERROR:\n", proc_pdf.stdout, proc_pdf.stderr)
        raise SystemExit(1)
    return docx.with_suffix(".pdf")


def pages_text(pdf: Path) -> list[str]:
    return [p.extract_text() or "" for p in PdfReader(str(pdf)).pages]


squash = lambda s: re.sub(r"\s+", "", s)


def to_roman(num: int) -> str:
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = []
    for v, sym in vals:
        while num >= v:
            out.append(sym)
            num -= v
    return "".join(out)


def heading_pages(pdf: Path) -> dict[str, str]:
    texts = [squash(t) for t in pages_text(pdf)]
    toc = json.loads((RENDER / "toc_entries.json").read_text())
    start = next(i for i, t in enumerate(texts) if i > 1 and "BABI" in t[:16] and "PENDAHULUAN" in t[:40])
    pages, cursor = {}, start
    for e in toc:
        key = squash(e["search"].replace("*", ""))
        if e.get("front"):
            i = next((j for j in range(2, start) if key in texts[j]), None)
            if i is None:
                raise SystemExit(f"front heading not found: {e['text']} (key={key})")
            pages[e["text"]] = to_roman(i)
        else:
            i = next((j for j in range(cursor, len(texts)) if key in texts[j]), None)
            if i is None:
                raise SystemExit(f"heading not found: {e['text']} (key={key})")
            pages[e["text"]] = str(i - start + 1)
            cursor = i
    return pages


pass1 = build(RENDER / f"{NAME}_pass1.docx")
toc_pages_file = RENDER / "toc_pages.json"
p1_pages = heading_pages(pass1)
toc_pages_file.write_text(json.dumps(p1_pages, indent=2, ensure_ascii=False))

final_pdf = build(RENDER / f"{NAME}.docx", toc_pages_file)
p2_pages = heading_pages(final_pdf)
assert p2_pages == p1_pages, f"Page numbers shifted between passes!\nPass1: {p1_pages}\nPass2: {p2_pages}"

texts = [squash(t) for t in pages_text(final_pdf)]
problems = []
for t in json.loads((RENDER / "table_checks.json").read_text()):
    cap = squash(t["caption"])
    p = next((i for i, x in enumerate(texts) if cap in x), None)
    last = next((squash(c)[:20] for c in t["last"] if squash(c)), "")
    if p is None:
        problems.append(f"caption not found: {t['caption']}")
    elif last and last not in texts[p]:
        problems.append(f"split or moved table: {t['caption']} (last row '{last}' not on page {p + 1})")

reader = PdfReader(str(final_pdf))
links = sum(1 for a in (reader.pages[1].get("/Annots") or []) if a.get_object().get("/Subtype") == "/Link")
print(f"Compiled OK! pages={len(reader.pages)} | TOC links={links} | table problems={len(problems)}")
for k, v in p2_pages.items():
    print(f"  p.{v:>2} | {k}")
for pr in problems:
    print("  PROBLEM:", pr)

for ext in ("docx", "pdf"):
    (OUT_DIR / f"{NAME}.{ext}").write_bytes((RENDER / f"{NAME}.{ext}").read_bytes())
print(f"Saved: {OUT_DIR / (NAME + '.docx')} and {OUT_DIR / (NAME + '.pdf')}")
