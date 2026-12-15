
import csv
import json
import ollama

from pypdf import PdfReader

from config import (
    BASE_DIR,
    DOCUMENTS_DIR,
    EMBEDDINGS_FILE,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

def split_into_chunks(text):
    """Split text into overlapping word-based chunks."""

    words = text.split()

    if not words:
        return []

    chunks = []

    start = 0

    while start < len(words):

        end = start + CHUNK_SIZE

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def read_txt(file_path):
    """Extract text from a TXT file."""

    text = file_path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    return [{
        "text": text,
        "page": None
    }]


def read_pdf(file_path):
    """Extract text from every page of a PDF."""

    reader = PdfReader(str(file_path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "text": text,
                "page": page_number
            })

    return pages



def read_csv(file_path):
    """Read CSV reviews and preserve their structured fields."""

    sections = []

    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row_number, row in enumerate(reader, start=2):

            title = row.get("Title", "")
            date = row.get("Date", "")
            rating = row.get("Rating", "")
            review = row.get("Review", "")

            text = f"""
Title: {title}
Date: {date}
Rating: {rating}
Review: {review}
"""

            sections.append({
                "text": text,
                "record": row_number,
                "title": title,
                "date": date,
                "rating": rating
            })

    return sections



def discover_files():
    """Find all supported files inside documents folder."""

    supported_extensions = {".txt", ".pdf", ".csv"}

    files = []

    for file_path in DOCUMENTS_DIR.rglob("*"):

        if file_path.is_file():
            if file_path.suffix.lower() in supported_extensions:
                files.append(file_path)

    return sorted(files, key=lambda path: str(path))



def load_document(file_path):
    """Choose the correct reader based on file extension."""

    extension = file_path.suffix.lower()

    if extension == ".txt":
        return read_txt(file_path)

    elif extension == ".pdf":
        return read_pdf(file_path)

    elif extension == ".csv":
        return read_csv(file_path)

    else:
        return []


def create_embeddings():

    files = discover_files()

    if not files:
        print("No supported documents found.")
        return

    records = []

    total_chunks = 0

    print(f"\nFound {len(files)} files.")

    for file_index, file_path in enumerate(files, start=1):

        print(
            f"\nProcessing file {file_index}/{len(files)}: "
            f"{file_path.name}"
        )

        try:
            sections = load_document(file_path)

            for section in sections:

                chunks = split_into_chunks(section["text"])

                for chunk_index, chunk in enumerate(chunks, start=1):

                    print(
                        f"Generating embedding for "
                        f"{file_path.name} - chunk {chunk_index}"
                    )

                    response = ollama.embed(
                        model=EMBED_MODEL,
                        input=chunk
                    )

                    # Store source information with each chunk
                    
                    records.append({
                        "id": len(records) + 1,
                        "source": str(file_path.relative_to(BASE_DIR)),
                        "page": section.get("page"),
                        "record": section.get("record"),

                        # Structured CSV metadata
                        "title": section.get("title"),
                        "date": section.get("date"),
                        "rating": section.get("rating"),

                        "chunk_number": chunk_index,
                        "text": chunk,
                        "embedding": response.embeddings[0]
                    })


                    total_chunks += 1

        except Exception as error:
            print(
                f"Error processing {file_path.name}: {error}"
            )

    with open(
        EMBEDDINGS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            records,
            file,
            ensure_ascii=False
        )

    print("\n================================")
    print("INGESTION COMPLETED")
    print("================================")
    print(f"Files discovered: {len(files)}")
    print(f"Chunks embedded: {total_chunks}")
    print(f"Saved to: {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    create_embeddings()
