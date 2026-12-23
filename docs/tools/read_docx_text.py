import sys
from docx import Document

for path in sys.argv[1:]:
    print("=" * 70)
    print("FILE:", path)
    print("=" * 70)
    doc = Document(path)
    body = doc.element.body
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    for child in body.iterchildren():
        tag = child.tag.split('}')[-1]
        if tag == 'p':
            p = Paragraph(child, doc)
            text = p.text.strip()
            if text:
                print(f"[{p.style.name}] {text}")
        elif tag == 'tbl':
            t = Table(child, doc)
            print("--- TABLE ---")
            for row in t.rows:
                cells = [c.text.strip().replace("\n", " / ") for c in row.cells]
                print(" | ".join(cells))
            print("--- END TABLE ---")
    print()
