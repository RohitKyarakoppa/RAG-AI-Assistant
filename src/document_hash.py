import hashlib


def calculate_file_hash(pdf_file):
    pdf_file.seek(0)

    file_bytes = pdf_file.read()

    pdf_file.seek(0)

    return hashlib.sha256(file_bytes).hexdigest()