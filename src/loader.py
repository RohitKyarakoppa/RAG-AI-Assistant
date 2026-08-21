from pypdf import PdfReader


def load_pdf(pdf_file):
    documents = []

    reader = PdfReader(pdf_file)

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if text.strip():
            documents.append(
                {
                    "page_content": text,
                    "metadata": {
                        "source": getattr(
                            pdf_file,
                            "name",
                            "uploaded_document.pdf"
                        ),
                        "page": page_number + 1
                    }
                }
            )

    return documents