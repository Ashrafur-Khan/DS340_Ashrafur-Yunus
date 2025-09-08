# get_data.py
# Usage:
#   conda activate druggen
#   python get_data.py --split 70,20,10 --outdir data

import argparse, os
from datasets import load_dataset, DatasetDict

def parse_ratio(txt):
    parts = [int(x) for x in txt.split(",")]
    if sum(parts) != 100 or len(parts) != 3:
        raise ValueError("Use three integers that sum to 100, e.g., 70,20,10")
    return parts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="approved_drug_target",
                    choices=["approved_drug_target","uniprot_sequence"])
    ap.add_argument("--split", default="70,20,10", help="train,val,test ratios (must sum to 100)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()

    train_pct, val_pct, test_pct = parse_ratio(args.split)

    print(f"Loading dataset config: {args.config}")
    ds = load_dataset("alimotahharynia/approved_drug_target", args.config)

    # Some HF datasets come with only a 'train' split holding the full data
    full = ds["train"].shuffle(seed=args.seed)
    n = len(full)
    n_train = n * train_pct // 100
    n_val = n * val_pct // 100
    n_test = n - n_train - n_val

    idx_train = range(0, n_train)
    idx_val   = range(n_train, n_train + n_val)
    idx_test  = range(n_train + n_val, n)

    dsd = DatasetDict({
        "train": full.select(idx_train),
        "validation": full.select(idx_val),
        "test": full.select(idx_test),
    })

    os.makedirs(args.outdir, exist_ok=True)

    # Save as JSONL (good for inspection) and Arrow (fast for training)
    dsd["train"].to_json(os.path.join(args.outdir, "train.jsonl"))
    dsd["validation"].to_json(os.path.join(args.outdir, "validation.jsonl"))
    dsd["test"].to_json(os.path.join(args.outdir, "test.jsonl"))

    dsd.save_to_disk(os.path.join(args.outdir, "hf_arrow"))

    print(f"Split sizes → train:{len(dsd['train'])}  val:{len(dsd['validation'])}  test:{len(dsd['test'])}")
    print(f"Wrote JSONL files to: {args.outdir}/")
    print(f"Saved HF Arrow dataset to: {args.outdir}/hf_arrow/")

if __name__ == "__main__":
    main()
