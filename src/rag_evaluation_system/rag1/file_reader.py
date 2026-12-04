import re
from pathlib import Path

import pymupdf


def extract_paragraphs(pdf_path: str | Path) -> list[str]:
    """Extract paragraphs from a PDF and return them as a list of strings."""

    paragraphs = []

    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            # Get blocks from the page
            blocks = page.get_text("blocks")

            # Sort blocks from top to bottom
            blocks = sorted(blocks, key=lambda b: (b[1], b[0]))

            for block in blocks:
                text = block[4]

                # Replace line breaks inside a paragraph with spaces
                text = re.sub(r"[\r\n]+", " ", text).strip()

                if text:
                    paragraphs.append(text)

    return paragraphs


# print(len(extract_paragraphs(Path("data/pdfs/Penguins_ACL.pdf"))))