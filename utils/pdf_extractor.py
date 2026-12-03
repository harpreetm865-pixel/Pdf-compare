import re

import pymupdf


def extract_pdf_text(pdf_path):
    """Return the PDF text as one paragraph (text block) per line."""
    paragraphs = []

    with pymupdf.open(pdf_path) as pdf:
        for page in pdf:
            # sort=True keeps blocks in natural reading order
            for block in page.get_text("blocks", sort=True):
                if block[6] != 0:  # skip image blocks
                    continue
                text = re.sub(r"\s+", " ", block[4]).strip()
                if text:
                    paragraphs.append(text)

    return "\n".join(paragraphs)
