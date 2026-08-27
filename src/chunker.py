try:
    from src.loader import load_pdf
except ImportError:
    from loader import load_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(pdf_file):

    documents = load_pdf(pdf_file)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = []

    for document in documents:

        split_texts = text_splitter.split_text(
            document["page_content"]
        )

        for text in split_texts:

            chunks.append(
                {
                    "page_content": text,
                    "metadata": document["metadata"]
                }
            )

    return chunks