"""
MetaMathQA SFT data for Experiment Type 2, and the GSM8K / MATH test sets.

Split (fixed by split_seed, independent of the training seed):
  - validation: n_val_per_source original GSM8K-train and MATH-train questions, drawn among the originals that have an
    AnsAug example. Every MetaMathQA example whose original_question is held out (all 8 augmentation types) is removed
    from the training pool. Each validation item keeps its first AnsAug response (for the response loss) and that
    response's `The answer is:` value as gold.
  - train: a uniform sample of n_train examples from the remaining pool, skipping (and counting) examples whose
    prompt + response + EOS exceeds max_length tokens.

Prompt and response are tokenized separately and concatenated, so the prompt tokens are exactly those seen at
generation time. Labels are -100 on the prompt.
"""

import numpy as np
import torch
from datasets import load_dataset

TEMPLATE = ("Below is an instruction that describes a task. Write a response that appropriately completes the "
            "request.\n\n### Instruction:\n{query}\n\n### Response:\n")
ANSWER_MARK = "The answer is:"


def extract_answer(text):
    """Text after the first `The answer is:` up to the end of that line; None if the marker is absent."""
    if ANSWER_MARK not in text:
        return None
    return text.split(ANSWER_MARK, 1)[1].strip().split("\n", 1)[0].strip()


def last_boxed(solution):
    """Content of the last \\boxed{...} in a MATH solution (brace-matched)."""
    start = solution.rindex("\\boxed{") + len("\\boxed{")
    depth = 1
    for i in range(start, len(solution)):
        depth += {"{": 1, "}": -1}.get(solution[i], 0)
        if depth == 0:
            return solution[start:i]
    raise ValueError(f"unbalanced \\boxed in: {solution[-200:]!r}")


def tokenize_example(tokenizer, query, response):
    prompt_ids = tokenizer(TEMPLATE.format(query=query), add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(response, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    return {"input_ids": prompt_ids + response_ids, "labels": [-100] * len(prompt_ids) + response_ids,
            "n_resp": len(response_ids)}


def build_metamath_splits(tokenizer, n_train, n_val_per_source, max_length, split_seed):
    mm = load_dataset("meta-math/MetaMathQA", split="train")
    types, queries, responses, origs = mm["type"], mm["query"], mm["response"], mm["original_question"]
    rng = np.random.default_rng(split_seed)

    val, held_out = [], set()
    for src in ("GSM", "MATH"):
        first_ansaug = {}
        for i, t in enumerate(types):
            if t == f"{src}_AnsAug" and origs[i] not in first_ansaug:
                first_ansaug[origs[i]] = i
        # validation candidates need a gold answer: some AnsAug responses end in an empty `The answer is: `
        no_gold = {o for o, i in first_ansaug.items() if not extract_answer(responses[i])}
        print(f"{src}: {len(no_gold)} of {len(first_ansaug)} originals have no answer in their first AnsAug response; "
              f"not validation candidates")
        keys = sorted(o for o in first_ansaug if o not in no_gold)
        for k in rng.choice(len(keys), n_val_per_source, replace=False):
            i = first_ansaug[keys[k]]
            assert queries[i] == origs[i], "AnsAug query differs from its original question"
            held_out.add(origs[i])
            ex = tokenize_example(tokenizer, queries[i], responses[i])
            gold = extract_answer(responses[i])
            assert gold, f"no answer in validation response: {responses[i][-200:]!r}"
            val.append({"source": src.lower(), "query": queries[i], "gold": gold, **ex})

    pool = np.array([i for i in range(len(types)) if origs[i] not in held_out])
    print(f"MetaMathQA: {len(types)} examples; validation holds out {len(held_out)} original questions "
          f"({n_val_per_source} GSM + {n_val_per_source} MATH) and their {len(types) - len(pool)} derived examples")
    rng.shuffle(pool)
    train, n_too_long, chunk = [], 0, 4096
    for c in range(0, len(pool), chunk):
        for i in pool[c:c + chunk]:
            ex = tokenize_example(tokenizer, queries[i], responses[i])
            if len(ex["input_ids"]) > max_length:
                n_too_long += 1
                continue
            train.append({"type": types[i], **ex})
            if len(train) == n_train:
                break
        if len(train) == n_train:
            break
    assert len(train) == n_train, f"pool ran out: {len(train)} < {n_train}"
    n_tok = sum(len(e["input_ids"]) for e in train)
    n_gsm = sum(e["type"].startswith("GSM") for e in train)
    print(f"Train: {n_train} examples ({n_gsm} GSM-, {n_train - n_gsm} MATH-derived), {n_tok:,} tokens, "
          f"{sum(e['n_resp'] for e in train):,} response tokens; skipped {n_too_long} examples > {max_length} tokens")
    return train, val


def load_test_sets(gsm8k_n, math_test, math_n):
    """First gsm8k_n GSM8K-test and first math_n MATH-test problems as {'source', 'query', 'gold'}.
    math_test 'full': the 5,000-problem MATH test (DigitalLearningGmbH/MATH-lighteval), gold = last \\boxed{} of the
    solution. 'math500': the 500-problem subset of Lightman et al. (HuggingFaceH4/MATH-500), gold = its `answer`."""
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    if math_test == "full":
        mth = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="test")
        golds, subjects = [last_boxed(s) for s in mth["solution"]], mth["type"]
    elif math_test == "math500":
        mth = load_dataset("HuggingFaceH4/MATH-500", split="test")
        golds, subjects = mth["answer"], mth["subject"]
    else:
        raise ValueError(f"Unknown math_test {math_test!r}")
    assert gsm8k_n <= len(gsm) and math_n <= len(mth), (gsm8k_n, len(gsm), math_n, len(mth))
    gsm_items = [{"source": "gsm", "query": ex["question"], "gold": ex["answer"].split("####")[-1].strip()}
                 for ex in gsm.select(range(gsm8k_n))]
    math_items = [{"source": "math", "query": mth[i]["problem"], "gold": golds[i], "level": mth[i]["level"],
                   "subject": subjects[i]} for i in range(math_n)]
    return gsm_items, math_items


def collate(examples, pad_id, device):
    """Right-pad a micro-batch: input_ids, attention_mask, labels (−100 on prompt and padding)."""
    L = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), L), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), L), -100, dtype=torch.long)
    mask = torch.zeros((len(examples), L), dtype=torch.long)
    for r, e in enumerate(examples):
        n = len(e["input_ids"])
        ids[r, :n] = torch.tensor(e["input_ids"])
        labels[r, :n] = torch.tensor(e["labels"])
        mask[r, :n] = 1
    return ids.to(device), mask.to(device), labels.to(device)
