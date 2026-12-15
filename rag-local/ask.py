
import json
import math
import re
import ollama

from datetime import datetime

from config import (
    EMBEDDINGS_FILE,
    EMBED_MODEL,
    CHAT_MODEL,
    TOP_K
)


# ----------------------------------------
# 1. Load stored embeddings
# ----------------------------------------

def load_embeddings():

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            "Embeddings not found. Run python3 ingest.py first."
        )

    with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# ----------------------------------------
# 2. Calculate similarity
# ----------------------------------------

def cosine_similarity(vector_a, vector_b):

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# ----------------------------------------
# 3. Group chunks into reviews
# ----------------------------------------

def get_reviews(records):

    reviews = {}

    for record in records:

        record_number = record.get("record")

        if record_number is None:
            continue

        key = (record["source"], record_number)

        if key not in reviews:

            reviews[key] = {
                "source": record["source"],
                "record": record_number,
                "title": record.get("title"),
                "date": record.get("date"),
                "rating": record.get("rating"),
                "chunks": []
            }

        reviews[key]["chunks"].append(record["text"])

    for review in reviews.values():
        review["text"] = "\n".join(review["chunks"])

    return list(reviews.values())


# ----------------------------------------
# 4. Detect dates in questions
# ----------------------------------------

def extract_date(question):

    question = question.lower()

    # Format: 2024-02-14
    iso_match = re.search(
        r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b",
        question
    )

    if iso_match:

        year, month, day = map(int, iso_match.groups())

        try:
            return month, day, year
        except ValueError:
            return None

    # Format: Feb 14th, February 14, February 14th 2024
    month_match = re.search(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|"
        r"apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)\s+"
        r"(\d{1,2})(?:st|nd|rd|th)?"
        r"(?:,?\s+(20\d{2}))?\b",
        question
    )

    if month_match:

        month_text, day_text, year_text = month_match.groups()

        try:
            parsed = datetime.strptime(
                month_text[:3].title(),
                "%b"
            )

            month = parsed.month
            day = int(day_text)
            year = int(year_text) if year_text else None

            datetime(2024, month, day)

            return month, day, year

        except ValueError:
            return None

    return None


# ----------------------------------------
# 5. Exact date search
# ----------------------------------------

def search_by_date(question, reviews):

    date_info = extract_date(question)

    if not date_info:
        return False

    month, day, year = date_info

    matching_reviews = []

    for review in reviews:

        date_text = review.get("date")

        if not date_text:
            continue

        try:
            review_date = datetime.strptime(
                date_text.strip(),
                "%Y-%m-%d"
            )

            if (
                review_date.month == month
                and review_date.day == day
                and (
                    year is None
                    or review_date.year == year
                )
            ):
                matching_reviews.append(review)

        except ValueError:
            continue

    print("\n========== EXACT DATE SEARCH ==========\n")

    if not matching_reviews:
        print("No reviews found for that date.")
        return True

    for review in matching_reviews:

        print(f"Title: {review['title']}")
        print(f"Date: {review['date']}")
        print(f"Rating: {review['rating']}")
        print(f"Review: {review['text']}")
        print(f"Source: {review['source']}")
        print(f"CSV row: {review['record']}")
        print("-" * 60)

    print(f"Total matching reviews: {len(matching_reviews)}")

    return True


# ----------------------------------------
# 6. Exact review count
# ----------------------------------------

def count_reviews(question, reviews):

    question_lower = question.lower()

    count_keywords = [
        "how many reviews",
        "total reviews",
        "number of reviews",
        "count reviews",
        "total number of reviews"
    ]

    if not any(
        keyword in question_lower
        for keyword in count_keywords
    ):
        return False

    csv_reviews = [
        review for review in reviews
        if review["source"].lower().endswith(".csv")
    ]

    print("\n========== REVIEW COUNT ==========\n")
    print(f"Total CSV reviews: {len(csv_reviews)}")

    return True


# ----------------------------------------
# 7. Exact rating search
# ----------------------------------------

def search_by_rating(question, reviews):

    question_lower = question.lower()

    rating_match = re.search(
        r"\b([1-5])\s*[- ]?\s*star\b",
        question_lower
    )

    if not rating_match:
        rating_match = re.search(
            r"\brating\s*(?:of\s*)?([1-5])\b",
            question_lower
        )

    if not rating_match:
        return False

    rating = rating_match.group(1)

    matching_reviews = [
        review for review in reviews
        if str(review.get("rating", "")).strip() == rating
    ]

    print(f"\n========== {rating}-STAR REVIEWS ==========\n")

    print(f"Total matching reviews: {len(matching_reviews)}")

    for review in matching_reviews:

        print(f"Title: {review['title']}")
        print(f"Date: {review['date']}")
        print(f"Rating: {review['rating']}")
        print(f"Review: {review['text']}")
        print("-" * 60)

    return True


# ----------------------------------------
# 8. Semantic search
# ----------------------------------------

def retrieve_relevant_chunks(question, records):

    response = ollama.embed(
        model=EMBED_MODEL,
        input=question
    )

    question_embedding = response.embeddings[0]

    results = []

    for record in records:

        score = cosine_similarity(
            question_embedding,
            record["embedding"]
        )

        results.append({
            "source": record["source"],
            "page": record.get("page"),
            "record": record.get("record"),
            "chunk_number": record["chunk_number"],
            "text": record["text"],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:TOP_K]


# ----------------------------------------
# 9. Generate answer using Ollama
# ----------------------------------------

def semantic_question(question, records):

    relevant_chunks = retrieve_relevant_chunks(
        question,
        records
    )

    context_parts = []

    for index, item in enumerate(relevant_chunks, start=1):

        context_parts.append(
            f"""
Context {index}
Source: {item['source']}
CSV row: {item['record']}

Content:
{item['text']}
"""
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a document analysis assistant.

Answer using only the supplied document content.

Rules:
1. Do not invent information.
2. If the context does not contain the answer, say so.
3. Explain your answer clearly.
4. Mention the source when useful.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}
"""

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("\n========== ANSWER ==========\n")
    print(response.message.content)

    print("\n======= RETRIEVED CHUNKS =======\n")

    for item in relevant_chunks:

        print(f"Source: {item['source']}")
        print(f"CSV row: {item['record']}")
        print(f"Chunk: {item['chunk_number']}")
        print(f"Similarity: {item['score']:.4f}")
        print("-" * 40)


# ----------------------------------------
# 10. Main question handler
# ----------------------------------------

def ask_question(question):

    records = load_embeddings()

    reviews = get_reviews(records)

    # First: exact date search
    if search_by_date(question, reviews):
        return

    # Second: exact count
    if count_reviews(question, reviews):
        return

    # Third: exact rating search
    if search_by_rating(question, reviews):
        return

    # Finally: semantic search
    semantic_question(question, records)


# ----------------------------------------
# 11. Run application
# ----------------------------------------

if __name__ == "__main__":

    while True:

        question = input(
            "\nAsk a question (type 'exit' to quit): "
        ).strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if question:
            ask_question(question)
