import timeit
from pathlib import Path
from chunking import sentence_chunk_text, chunk_text, token_chunk_text
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "BAAI/bge-small-en-v1.5"
)

def evaluate_chunks(chunks: list[str]) -> dict:
    if not chunks:
        return {
            "chunk_count": 0,
            "avg_length": 0,
            "max_length": 0
        }

    lengths = [len(chunk) for chunk in chunks]

    return {
        "chunk_count": len(chunks),
        "avg_length": sum(lengths) / len(lengths),
        "max_length": max(lengths)
    }

def main():

    CHUNK_SIZE = 500
    OVERLAP = 100

    text = Path("sample.txt").read_text(encoding="utf-8")
    duration = timeit.timeit(
        lambda: sentence_chunk_text(text, CHUNK_SIZE),
        number=1000
    )
    time2 = duration / 1000 * 1000

    sentence_chunk_result = sentence_chunk_text(text, CHUNK_SIZE)



    print(f"Sentence aware chunking : {sentence_chunk_result[:2]},\n Evaluation metrics: {evaluate_chunks(sentence_chunk_result)},\n Time of execiution: {time2:.6f} ms \n")  # :.6f


    duration1 = timeit.timeit(
        lambda: chunk_text(text, CHUNK_SIZE, OVERLAP),
        number=1000
    )
    time1 = duration1 / 1000 * 1000
    fixed_chunk_result = chunk_text(text, CHUNK_SIZE, OVERLAP)



    print(f"Fixed chunking: {fixed_chunk_result[:2]},\n Evaluation metrics: {evaluate_chunks(fixed_chunk_result)},\n Time of execiution: {time1:.6f} ms\n")

    duration3 = timeit.timeit(
        lambda: token_chunk_text(text, 128, 32, tokenizer),
        number=1000
    )

    time3 = duration3 / 1000 * 1000
    result = token_chunk_text(
        text,
        chunk_size=128,
        overlap=32,
        tokenizer=tokenizer
    )

    print(f"Token chunking: {result[:2]},\n Evaluation metrics: {evaluate_chunks(result)},\n Time of execiution: {time3:.6f} ms\n")

if __name__ == "__main__":
    main()
