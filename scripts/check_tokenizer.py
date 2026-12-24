"""Compare nanoinfer token ids (ni_tokenize output) with the Hugging Face `tokenizers` reference."""

import argparse
import json

from tokenizers import Tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-json", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--ids", required=True, help="one id per line, from ni_tokenize")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    text = open(a.text, encoding="utf-8", newline="").read()
    ref = Tokenizer.from_file(a.tokenizer_json).encode(text, add_special_tokens=False).ids
    ours = [int(x) for x in open(a.ids)]
    first_diff = next((i for i, (x, y) in enumerate(zip(ours, ref)) if x != y), None)
    res = {"chars": len(text), "hf_tokens": len(ref), "ni_tokens": len(ours), "identical": ours == ref, "first_diff": first_diff}
    if first_diff is not None:
        i = first_diff
        res["context_hf"], res["context_ni"] = ref[max(0, i - 3) : i + 5], ours[max(0, i - 3) : i + 5]
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
