"""
spectral_realloc_scifact.py — open question #13a: apakah gap corpus-retrieval
(SciFact 0.341 post-hoc vs 0.647 MiniLM) tertutup oleh W linear di atas BERT
beku yang dilatih pada pasangan UNSUPERVISED dari korpus sendiri?

Pasangan: (judul, abstrak) tiap dokumen SciFact — inverse-cloze-style, TANPA
qrels/queries (level akses = whitening in-domain yang juga melihat korpus).
In-batch negatives = dokumen lain se-korpus (sains semua) -> confusable
structure yang benar, berbeda dari wiki-span yang gagal.

Kontrol: shuffled positives; 3 seed. Referensi: identity 0.165;
whiten in-domain 0.304; softwhiten-0.75 0.341; MiniLM 0.647.
"""
import io
import json
import zipfile

import numpy as np
import torch

import prepare
import train as T
from beir_eval import CORPUS_CACHE, QUERY_CACHE, _cache_scifact, eval_embeddings
from spectral_surgery import eval_stsb_from_embeddings
from spectral_reallocator import train_linear

DEVICE = "cuda"


def load_title_abstract():
    """Judul & abstrak TERPISAH (cache corpus lama sudah menggabung)."""
    zf = zipfile.ZipFile(prepare.CACHE_DIR / "scifact.zip")
    titles, absts, ids = [], [], []
    with zf.open("scifact/corpus.jsonl") as f:
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            d = json.loads(line)
            t = d.get("title", "").strip()
            a = d.get("text", "").strip()
            if len(t) > 10 and len(a) > 50:
                ids.append(str(d["_id"])); titles.append(t); absts.append(a)
    return ids, titles, absts


def main():
    _cache_scifact()
    with open(CORPUS_CACHE, "r", encoding="utf-8") as f:
        docs = json.load(f)
    with open(QUERY_CACHE, "r", encoding="utf-8") as f:
        qq = json.load(f)
    queries, qrels = qq["queries"], qq["qrels"]
    doc_ids = list(docs.keys())
    _, titles, absts = load_title_abstract()
    print(f"{len(titles)} pasangan (judul, abstrak)")

    with open(prepare.CACHE_DIR / "stsb_dev.json", "r", encoding="utf-8") as f:
        dev = json.load(f)
    gold = np.array([d["label"] for d in dev])

    cfg = T.cfg
    tokenizer, encoder, _, _, _, _ = T.build_models(cfg)
    encoder.eval()
    enc = T.encode_sentences_factory(encoder, tokenizer, cfg)
    print("Encoding ...")
    Tt = enc(titles); Ab = enc(absts)
    D = enc([docs[i] for i in doc_ids])
    Q = enc([queries[q] for q in qrels])
    E1 = enc([d["s1"] for d in dev]); E2 = enc([d["s2"] for d in dev])
    del encoder
    torch.cuda.empty_cache()

    n = Tt.shape[0]; n_va = n // 10
    rows = []

    def evaluate(label, f):
        nd = eval_embeddings(f(D), f(Q), qrels, doc_ids, f"{label}/scifact")
        m = eval_stsb_from_embeddings(f(E1), f(E2), gold)
        rows.append((label, nd, m["recall_at_1"]))
        print(f"[{label:30s}] SciFact={nd:.4f}  STS-B R@1={m['recall_at_1']:.4f}")

    evaluate("identity", lambda X: X.float())
    for seed in [0, 1, 2]:
        f, vl, nstep, cond = train_linear(Tt[:-n_va], Ab[:-n_va], Tt[-n_va:], Ab[-n_va:],
                                          seed, mode="full", lr=3e-4, wd=1e-4)
        print(f"  (seed {seed}: val {vl:.4f} @ {nstep} steps, cond(W)={cond:.1f})")
        evaluate(f"W-full/title-abstract/seed{seed}", f)
    perm = torch.randperm(n - n_va)
    f, _, _, _ = train_linear(Tt[:-n_va], Ab[:-n_va][perm], Tt[-n_va:], Ab[-n_va:], 0, mode="full")
    evaluate("W-full/SHUFFLED/seed0", f)

    with open("spectral_realloc_scifact.tsv", "w", encoding="utf-8") as f:
        f.write("variant\tscifact_ndcg10\tstsb_r1\n")
        for r in rows:
            f.write(f"{r[0]}\t{r[1]:.4f}\t{r[2]:.4f}\n")
    print("\nWrote spectral_realloc_scifact.tsv")
    print("Referensi: whiten in-domain 0.3035; softwhiten-0.75 0.3408; MiniLM 0.6469.")


if __name__ == "__main__":
    main()
