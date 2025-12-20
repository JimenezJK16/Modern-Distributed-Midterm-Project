import json
import random
from pathlib import Path
from collections import Counter

from google import genai


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "mhealth_train_qa_stage2_cls.json"
TEST_PATH  = ROOT / "data" / "mhealth_test_qa_stage2_cls.json"

MODEL = "gemini-2.5-flash"   # fast + good for classification
K_SHOT = 6                   # number of few-shot examples per query
MAX_TEST = 15                # evaluate on first N test items (raise later)


def load_dataset(path: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    # Many repos store as {"dataset": [...]} (yours does). :contentReference[oaicite:6]{index=6}
    return obj["dataset"] if isinstance(obj, dict) and "dataset" in obj else obj


def format_one(ex, include_answer: bool) -> str:
    qa = ex["qa_pair"]
    parts = [
        f"Q: {qa['Q']}",
        "Statistics:\n" + qa.get("smry", ""),
        "Trends:\n" + qa.get("trend_text", ""),
        "Correlations:\n" + qa.get("corr_text", ""),
        "A: " + (qa["A"] if include_answer else ""),
    ]
    return "\n".join(parts).strip()


def build_prompt(few_shot_examples, query_ex) -> str:
    header = (
        "You are an expert in human activity recognition from wearable sensor data.\n"
        "Return ONLY the activity label, exactly matching one of the labels seen in the examples.\n"
    )
    blocks = [header, "Examples:"]
    for i, ex in enumerate(few_shot_examples, 1):
        blocks.append(f"\nExample {i}:\n{format_one(ex, include_answer=True)}")

    blocks.append("\nNow classify this example:\n" + format_one(query_ex, include_answer=False))
    return "\n".join(blocks)


def clean_label(text: str) -> str:
    # Gemini may return extra whitespace; keep it simple.
    return (text or "").strip().splitlines()[0].strip()


def main():
    train = load_dataset(TRAIN_PATH)
    test = load_dataset(TEST_PATH)

    client = genai.Client()  # uses GEMINI_API_KEY automatically 

    correct = 0
    total = min(MAX_TEST, len(test))
    conf = Counter()

    for idx in range(total):
        query_ex = test[idx]
        few = random.sample(train, K_SHOT)

        prompt = build_prompt(few, query_ex)

        resp = client.models.generate_content(
            model=MODEL,
            contents=prompt,
        )

        pred = clean_label(resp.text)
        gold = query_ex["qa_pair"]["A"]

        conf[(gold, pred)] += 1
        correct += int(pred == gold)

        print(f"[{idx+1}/{total}] pred={pred!r} gold={gold!r}")

    acc = correct / total if total else 0.0
    print("\nAccuracy:", acc)

    # Show the most common confusions
    print("\nTop confusions (gold -> predicted):")
    for (gold, pred), n in conf.most_common(15):
        if gold != pred:
            print(f"{n:4d}  {gold}  ->  {pred}")


if __name__ == "__main__":
    main()

