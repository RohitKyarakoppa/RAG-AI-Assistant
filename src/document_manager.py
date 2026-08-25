import json
import os


METADATA_FILE = "data/document_metadata.json"


def save_document_metadata(filename, file_hash):
    os.makedirs("data", exist_ok=True)

    metadata = {
        "filename": filename,
        "file_hash": file_hash
    }

    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=4)


def load_document_metadata():
    if not os.path.exists(METADATA_FILE):
        return None

    with open(METADATA_FILE, "r") as f:
        return json.load(f)