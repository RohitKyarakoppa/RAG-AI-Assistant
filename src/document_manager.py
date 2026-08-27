import json
import os


METADATA_FILE = "data/document_metadata.json"


# --------------------------------------------------
# LOAD ALL DOCUMENT METADATA
# --------------------------------------------------

def load_document_metadata():

    if not os.path.exists(METADATA_FILE):
        return {}

    try:
        with open(
            METADATA_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    except (json.JSONDecodeError, OSError):

        return {}


# --------------------------------------------------
# GET ONE DOCUMENT
# --------------------------------------------------

def get_document_metadata(filename):

    metadata = load_document_metadata()

    return metadata.get(filename)


# --------------------------------------------------
# SAVE DOCUMENT METADATA
# --------------------------------------------------

def save_document_metadata(
    filename,
    file_hash
):

    os.makedirs(
        "data",
        exist_ok=True
    )

    metadata = load_document_metadata()

    metadata[filename] = {
        "file_hash": file_hash
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4
        )


# --------------------------------------------------
# DELETE DOCUMENT METADATA
# --------------------------------------------------

def delete_document_metadata(filename):

    metadata = load_document_metadata()

    if filename in metadata:

        del metadata[filename]

        with open(
            METADATA_FILE,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                metadata,
                f,
                indent=4
            )


def clear_all_metadata():
    """Clears all stored document metadata."""
    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, "w", encoding="utf-8") as f:
                json.dump({}, f)
        except Exception:
            pass