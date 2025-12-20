"""
qwen_llm_eval.py

A small evaluation engine for Human Activity Recognition (HAR) using an open-source
chat LLM (default: Qwen2.5-7B-Instruct) running inside Google Colab.

Primary use-case
----------------
You have dataset items like:

{
  "index": 0,
  "qa_pair": {
    "Q": "...",
    "smry": "...",
    "trend_text": "...",
    "corr_text": "...",
    "A": "Climbing stairs (1 min)"
  }
}

You want to:
1) Predict activity labels using ONLY the descriptions (Q + smry + trend_text + corr_text).
2) Compare single-agent predictions vs two-agent collaboration.
3) Compute accuracy against ground-truth A.

Design principles
-----------------
- Colab-friendly: model is loaded lazily once, then cached.
- Deterministic-ish: low temperature by default, label-only outputs.
- Robust outputs: parses a label from the model output and normalizes it.
- Long-context safety: trims oldest input text if token budget exceeded.
"""

from __future__ import annotations

import re
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ----------------------------
# Configuration (edit as needed)
# ----------------------------

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

# If you know all possible activity labels, put them here to force the model
# to choose ONLY from this set (recommended for cleaner evaluation).
# Example:
# LABEL_SET = [
#   "Walking",
#   "Running",
#   "Climbing stairs",
#   "Descending stairs",
#   "Sitting",
#   "Standing",
# ]
LABEL_SET: Optional[List[str]] = None

# Default generation behavior:
DEFAULT_MAX_NEW_TOKENS = 32
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.9

# Token budget for *input* messages (not counting the tokens the model will generate).
# Trimming prevents "context window exceeded" errors.
DEFAULT_MAX_INPUT_TOKENS = 6000

# Random sampling defaults
DEFAULT_SEED = 42


# ----------------------------
# Internal cached model objects
# ----------------------------

_tokenizer: Optional[AutoTokenizer] = None
_model: Optional[AutoModelForCausalLM] = None


def _load_model_once() -> None:
    """
    Lazily loads the model/tokenizer exactly once (per Python process).
    This is crucial for Colab: you want to load onto GPU a single time.
    """
    global _tokenizer, _model

    if _model is not None and _tokenizer is not None:
        return  # already loaded

    _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

    # 4-bit quantization makes 7B models feasible on free Colab T4 GPUs.
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.float16,
        load_in_4bit=True,
    )
    _model.eval()

    # Helpful sanity print in notebook logs:
    device = next(_model.parameters()).device
    print(f"[har_llm_eval] Loaded {MODEL_ID} on {device}")


# ----------------------------
# Text normalization utilities
# ----------------------------

def normalize_label(label: str) -> str:
    """
    Normalizes label text so minor formatting differences don't break evaluation.

    Examples:
      "Climbing stairs (1 min)" -> "climbing stairs"
      "  walking " -> "walking"
    """
    s = (label or "").lower().strip()
    s = re.sub(r"\(.*?\)", "", s)               # remove parenthetical durations, etc.
    s = re.sub(r"[^a-z0-9\s\-]", "", s)         # drop punctuation
    s = re.sub(r"\s+", " ", s).strip()          # collapse whitespace
    return s


def extract_label(model_text: str) -> str:
    """
    Extracts a single label from model output.

    We instruct the model to output ONLY a label, but models sometimes add fluff.
    We try to salvage a reasonable label by:
      1) looking for "Final answer:" or "Answer:"
      2) otherwise returning the first non-empty line
    """
    txt = (model_text or "").strip()

    # Try common patterns first:
    for pat in [r"final\s*answer\s*:\s*(.*)", r"answer\s*:\s*(.*)"]:
        m = re.search(pat, txt, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()

    # Fall back: first non-empty line
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return lines[0] if lines else txt


# ----------------------------
# Prompt building
# ----------------------------

def build_case_prompt(case_obj: Dict[str, Any]) -> str:
    """
    Builds the text shown to the model for one dataset item.
    IMPORTANT: We do NOT include the ground-truth "A".
    """
    qa = case_obj.get("qa_pair", {})

    parts = [
        f"Question:\n{qa.get('Q', '')}".strip(),
        "\n--- Summary stats ---\n" + (qa.get("smry", "") or "")[:1300],
        "\n--- Trend analysis ---\n" + (qa.get("trend_text", "") or "")[:1300],
        "\n--- Correlations ---\n" + (qa.get("corr_text", "") or "")[:1300],
    ]

    
    LABEL_SET = [
        'Standing still (1 min)',
        'Sitting and relaxing (1 min)',
        'Lying down (1 min)',
        'Walking (1 min)',
        'Climbing stairs (1 min)',
        'Waist bends forward (20x)',
        'Frontal elevation of arms (20x)',
        'Knees bending (crouching) (20x)',
        'Cycling (1 min)',
        'Jogging (1 min)',
        'Running (1 min)',
        'Jump front & back (20x)'
    ]

    # If you have a label set, force model to choose from it (very helpful).
    if LABEL_SET:
        label_list = "\n".join(f"- {x}" for x in LABEL_SET)
        parts.append(
            "\nYou MUST choose exactly one label from this list:\n"
            + label_list
            + "\nReturn ONLY the chosen label."
        )
    else:
        parts.append("\nReturn ONLY the activity label. No explanation.")

    return "\n".join(parts).strip()


# ----------------------------
# Token budgeting / trimming
# ----------------------------

def _message_tokens(messages: List[Dict[str, str]]) -> int:
    """
    Approximates token count for a list of chat messages using the model's chat template.
    """
    _load_model_once()
    assert _tokenizer is not None

    # Convert chat messages -> a single string in the model's expected format.
    formatted = _tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    return len(_tokenizer.encode(formatted))


def trim_messages_to_budget(
    messages: List[Dict[str, str]],
    max_input_tokens: int
) -> List[Dict[str, str]]:
    """
    Ensures the message list stays within max_input_tokens by dropping the OLDEST
    non-system messages first.

    Why:
    - Your smry/trend/corr texts can be long.
    - Multi-agent negotiation adds extra turns.
    - Trimming prevents context overflow.

    Policy:
    - Keep all system messages.
    - Drop earliest user/assistant messages until within budget.
    """
    if not messages:
        return messages

    system_msgs = [m for m in messages if m.get("role") == "system"]
    other_msgs = [m for m in messages if m.get("role") != "system"]

    base = system_msgs[:] if system_msgs else []
    trimmed = other_msgs[:]

    while trimmed and _message_tokens(base + trimmed) > max_input_tokens:
        trimmed.pop(0)

    return base + trimmed


# ----------------------------
# Model generation
# ----------------------------

def chat_generate(
    messages: List[Dict[str, str]],
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS
) -> str:
    """
    Runs the LLM on a set of chat messages and returns ONLY the newly generated text.

    Steps:
    1) Load model if needed
    2) Trim messages to fit input token budget
    3) Apply chat template (model-specific formatting)
    4) Generate
    5) Decode the new tokens only
    """
    _load_model_once()
    assert _tokenizer is not None and _model is not None

    messages = trim_messages_to_budget(messages, max_input_tokens=max_input_tokens)

    input_ids = _tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(_model.device)

    with torch.no_grad():
        out = _model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            #do_sample=False,
            temperature=temperature,
            #temperature=0.0,
            top_p=top_p,
            #top_p=1.0,
            pad_token_id=_tokenizer.eos_token_id,
        )

    new_tokens = out[0][input_ids.shape[-1]:]
    return _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ----------------------------
# Agents (single, collaborative, judge)
# ----------------------------

BASE_SYSTEM = (
    "You are an expert in human activity recognition from wearable sensors. "
    "Infer the most likely activity. "
    "Return ONLY the activity label."
)

JUDGE_SYSTEM = (
    "You are a Judge. You will receive the sensor description and two candidate labels. "
    "Choose the better label. Return ONLY the chosen label."
)


def single_agent_predict(
    case_obj: Dict[str, Any],
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
) -> str:
    """
    Single-agent prediction for one case.
    """
    case_text = build_case_prompt(case_obj)

    messages = [
        {"role": "system", "content": BASE_SYSTEM},
        {"role": "user", "content": case_text},
    ]
    out = chat_generate(messages, max_new_tokens=max_new_tokens)
    return extract_label(out)


def _agent_predict_label(
    system_prompt: str,
    case_text: str,
    max_new_tokens: int
) -> str:
    """
    Small helper: given a system prompt + case text, return an extracted label.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": case_text},
    ]
    out = chat_generate(messages, max_new_tokens=max_new_tokens)
    return extract_label(out)


def collaborative_predict(
    case_obj: Dict[str, Any],
    max_rounds: int = 3,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
) -> Tuple[str, Dict[str, Any]]:
    """
    Two-agent collaboration for one case.

    Flow:
      1) Agent A predicts label 'a'
      2) Agent B predicts label 'b'
      3) If they agree -> return that label
      4) If they disagree -> negotiation:
           up to max_rounds cycles where:
             - A sees B's label and can revise
             - B sees A's (revised) label and can revise
         If they converge -> return the agreed label
      5) If still disagree -> Judge chooses between final (a, b)

    Returns:
      (final_label, meta)
    where meta includes:
      - mode: agreed_initially / agreed_after_discussion / judge
      - a, b: final agent labels
      - judge: judge label if used
    """
    case_text = build_case_prompt(case_obj)

    a = _agent_predict_label(BASE_SYSTEM, case_text, max_new_tokens=max_new_tokens)
    b = _agent_predict_label(BASE_SYSTEM, case_text, max_new_tokens=max_new_tokens)
    a_init = a
    b_init = b


    if normalize_label(a) == normalize_label(b):
        return a, {"mode": "agreed_initially", "a": a, "b": b, "a_init": a_init, "b_init": b_init}

    # Negotiation loop: each cycle allows A and B to revise.
    for _ in range(max_rounds):
        # A revises after seeing B
        messages_a = [
            {"role": "system", "content": BASE_SYSTEM},
            {"role": "user", "content": case_text},
            {"role": "assistant", "content": f"My current label: {a}"},
            {"role": "user", "content": f"Agent B's label is: {b}. "
                                        f"You may revise your label. Return ONLY the label."}
        ]
        a_new = extract_label(chat_generate(messages_a, max_new_tokens=max_new_tokens))

        # B revises after seeing A_new
        messages_b = [
            {"role": "system", "content": BASE_SYSTEM},
            {"role": "user", "content": case_text},
            {"role": "assistant", "content": f"My current label: {b}"},
            {"role": "user", "content": f"Agent A's label is: {a_new}. "
                                        f"You may revise your label. Return ONLY the label."}
        ]
        b_new = extract_label(chat_generate(messages_b, max_new_tokens=max_new_tokens))

        a, b = a_new, b_new

        if normalize_label(a) == normalize_label(b):
            return a, {"mode": "agreed_after_discussion", "a_init": a_init, "b_init": b_init, "a": a, "b": b}

    # Still disagree -> judge selects between final a and b
    judge_user = (
        case_text
        + "\n\nCandidate labels:\n"
        + f"- Agent A: {a}\n"
        + f"- Agent B: {b}\n"
        + "\nPick ONE label. Return ONLY the label."
    )

    judge_choice = _agent_predict_label(JUDGE_SYSTEM, judge_user, max_new_tokens=max_new_tokens)
    return judge_choice, {"mode": "judge", "a": a, "b": b, "a_init": a_init, "b_init": b_init, "judge": judge_choice}


# ----------------------------
# Evaluation
# ----------------------------

@dataclass
class CaseResult:
    """
    Per-case evaluation record.
    """
    index: Any
    ground_truth: str
    single_pred: str
    single_ok: bool
    collab_pred: str
    collab_ok: bool
    collab_mode: str
    agent_a: Optional[str] = None
    agent_b: Optional[str] = None
    agent_a_init: Optional[str] = None
    agent_b_init: Optional[str] = None
    judge: Optional[str] = None


def evaluate(
    dataset: List[Dict[str, Any]],
    n: int = 10,
    seed: int = DEFAULT_SEED,
    max_rounds: int = 3,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
) -> Dict[str, Any]:
    """
    Runs single-agent and collaborative evaluation on n randomly sampled items.

    Returns a dict:
      {
        "n": <int>,
        "single_acc": <float>,
        "collab_acc": <float>,
        "results": [ {per-case dict}, ... ]
      }

    Notes:
    - Accuracy is computed using normalized string match.
    - Ground truth is taken from qa_pair["A"].
    """
    if not dataset:
        return {"n": 0, "single_acc": 0.0, "collab_acc": 0.0, "results": []}

    random.seed(seed)
    sample = random.sample(dataset, k=min(n, len(dataset)))

    correct_single = 0
    correct_collab = 0
    out_results: List[CaseResult] = []

    n = len(sample)

    for i, item in enumerate(sample):
        print(f"Running case {i+1}/{n}...")
        
        qa = item.get("qa_pair", {})
        gt = qa.get("A", "")
        gt_norm = normalize_label(gt)

        # Single-agent
        single = single_agent_predict(item, max_new_tokens=max_new_tokens)
        single_ok = (normalize_label(single) == gt_norm)
        correct_single += int(single_ok)

        # Collaborative
        collab, meta = collaborative_predict(
            item,
            max_rounds=max_rounds,
            max_new_tokens=max_new_tokens
        )
        collab_ok = (normalize_label(collab) == gt_norm)
        correct_collab += int(collab_ok)

        out_results.append(
            CaseResult(
                index=item.get("index"),
                ground_truth=gt,
                single_pred=single,
                single_ok=single_ok,
                collab_pred=collab,
                collab_ok=collab_ok,
                collab_mode=meta.get("mode", ""),
                agent_a=meta.get("a"),
                agent_b=meta.get("b"),
                agent_a_init=meta.get("a_init"),
                agent_b_init=meta.get("b_init"),
                judge=meta.get("judge"),
            )
        )

    n_eval = len(out_results)
    return {
        "n": n_eval,
        "single_acc": correct_single / n_eval,
        "collab_acc": correct_collab / n_eval,
        "results": [r.__dict__ for r in out_results],
    }
