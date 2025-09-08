# To Use:
#   conda activate druggen
#   python generate_smiles.py --fasta path/to/target.fasta --n 50 --unique 30 --out outputs/smiles.tsv

import argparse, os, sys, re, json, random
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from rdkit import Chem

MODEL_ID = "alimotahharynia/DrugGen"  # released checkpoint

def read_first_fasta_sequence(fpath: str) -> str:
    seq = []
    with open(fpath, "r") as f:
        for line in f:
            if not line.strip(): continue
            if line.startswith(">"):
                if seq: break
                continue
            seq.append(line.strip())
    if not seq:
        raise ValueError("No FASTA sequence found.")
    return "".join(seq)

def is_valid_smiles(s: str) -> bool:
    return Chem.MolFromSmiles(s) is not None

def extract_smiles(generated_text: str) -> str:
    # Expect "<|startoftext|><P>{AA...}<L>{SMILES}<|endoftext|>"
    # Keep everything after <L> up to <|endoftext|> (if present)
    part = generated_text.split("<L>")[-1]
    if "<|endoftext|>" in part:
        part = part.split("<|endoftext|>")[0]
    return part.strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True, help="path to a FASTA file with a single target protein sequence")
    ap.add_argument("--n", type=int, default=50, help="number of sequences to generate")
    ap.add_argument("--unique", type=int, default=30, help="minimum number of UNIQUE valid SMILES to keep")
    ap.add_argument("--out", default="outputs/smiles.tsv", help="output TSV file (smiles,valid)")
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--top_k", type=int, default=9)
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # 1) first we load protein sequence
    protein_seq = read_first_fasta_sequence(args.fasta)
    prompt = "<|startoftext|><P>" + protein_seq + "<L>"

    # 2) then load model + tokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)

    # 3) finally, generate
    inputs = tok(prompt, return_tensors="pt")
    all_texts = []
    unique_smiles = set()
    results = []

    # Generate in batches until we hit the unique target or try a few rounds
    attempts = 0
    while len(unique_smiles) < args.unique and attempts < 10:
        attempts += 1
        out = model.generate(
            **inputs,
            do_sample=True,
            top_k=args.top_k,
            top_p=args.top_p,
            max_length=args.max_length,
            num_return_sequences=min(args.n, 50)  # cap per round
        )
        texts = tok.batch_decode(out, skip_special_tokens=False)
        for t in texts:
            s = extract_smiles(t)
            if not s: continue
            valid = is_valid_smiles(s)
            results.append((s, int(valid)))
            if valid:
                unique_smiles.add(s)

    # 4) write the output
    # de-dup preserving first-seen validity flag
    seen = set()
    with open(args.out, "w") as f:
        f.write("smiles\tvalid\n")
        for s, v in results:
            if s in seen: continue
            seen.add(s)
            f.write(f"{s}\t{v}\n")

    print(f"Generated {len(results)} total; {sum(v for _,v in results)} valid; {len(unique_smiles)} unique valid.")
    print(f"Wrote: {args.out}")

if __name__ == "__main__":
    main()
