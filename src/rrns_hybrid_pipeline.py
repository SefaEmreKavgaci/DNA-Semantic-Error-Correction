# %% [markdown]
# Installs the only external libraries we need.
# -q keeps the notebook output tidy.

# %%
%pip install -q biopython sympy

# %% [markdown]
# All imports live in one cell so dependencies are obvious.
# random.seed(42) makes every run reproducible.
# Suppressing warnings avoids clutter when Biopython prints remarks.

# %%
import random, warnings, textwrap
from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher

from Bio import SeqIO
from Bio.Align import PairwiseAligner
from sympy.ntheory.modular import solve_congruence

# reproducibility
random.seed(42)
try:
    import numpy as np
    np.random.seed(42)
except ImportError:
    pass  # numpy will be installed later for metrics

warnings.filterwarnings("ignore")

# %%
# === DNA / RRNS constants =====================================================
BASE_MAP   = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
INV_MAP    = {v: k for k, v in BASE_MAP.items()}

MODULI     = [7,11,13,17,19]                # 3 information + 2 redundant residues
BLOCK_LEN  = 12                             # 12 bases → one RRNS block
SEG_LEN    = 100                            # 100-bp segments used for experiments

# Shared tuples for random-error generator
BASES = tuple(BASE_MAP.keys())
OTHER = {b: tuple(x for x in BASES if x != b) for b in BASES}
# ==============================================================================


# ───────────────────────────────────────────────────────────────────────────────
def read_fasta_sequences(file_path: str, segment_len: int = SEG_LEN) -> list[str]:
    """
    Load a FASTA file and (optionally) slice each record into fixed-length segments.

    Parameters
    ----------
    file_path : str
        Path to the FASTA file.
    segment_len : int, default SEG_LEN
        If >0, cut every record into non-overlapping chunks of this length.

    Returns
    -------
    list[str]
        Upper-case DNA segments; empty if no sequence met the length criterion.

    Raises
    ------
    FileNotFoundError
        If `file_path` does not exist.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found")

    segments: list[str] = []
    for rec in SeqIO.parse(file_path, "fasta"):
        seq = str(rec.seq).upper()
        if segment_len:
            for i in range(0, len(seq), segment_len):
                chunk = seq[i : i + segment_len]
                if len(chunk) == segment_len:
                    segments.append(chunk)
        else:
            segments.append(seq)
    return segments
# ───────────────────────────────────────────────────────────────────────────────


def introduce_ids_errors(
    seq: str,
    rates: dict = {"ins": 0.02, "del": 0.02, "sub": 0.02},
) -> str:
    """
    Introduce random Insertion / Deletion / Substitution (IDS) errors.

    Randomness is deterministic if `random.seed()` was set earlier.

    Parameters
    ----------
    seq : str
        Original (clean) DNA sequence.
    rates : dict
        Error probabilities; keys = 'ins', 'del', 'sub'.

    Returns
    -------
    str
        Corrupted sequence containing insertions, deletions, and substitutions.
    """
    out: list[str] = []
    i              = 0
    r_ins, r_del, r_sub = rates["ins"], rates["del"], rates["sub"]

    while i < len(seq):
        rnd = random.random()
        if rnd < r_ins:                           # insertion
            out.append(random.choice(BASES))
            out.append(seq[i])
            i += 1
        elif rnd < r_ins + r_del:                 # deletion  (skip one base)
            i += 1
        elif rnd < r_ins + r_del + r_sub:         # substitution
            out.append(random.choice(OTHER[seq[i]]))
            i += 1
        else:                                     # no error
            out.append(seq[i])
            i += 1
    return "".join(out)

# %%
from functools import reduce

# --- DNA ⇆ numeric ------------------------------------------------------------
# case-insensitive base→numeric
to_base4 = lambda seq: [BASE_MAP[b.upper()] for b in seq]

def nums_to_int(block: list[int]) -> int:
    """Convert base-4 digits to an integer via left-shift (x4)."""
    return reduce(lambda acc, d: (acc << 2) + d, block, 0)


# --- RRNS encode --------------------------------------------------------------
def rrns_encode_block(
    block_digits: list[int],
    moduli: list[int] = MODULI
) -> list[int]:
    n = nums_to_int(block_digits)
    return [n % m for m in moduli]

def rrns_encode_sequence(
    seq: str,
    moduli: list[int] = MODULI,
    block_len: int = BLOCK_LEN
) -> list[list[int]]:
    """
    Split `seq` into base-4 digits, chunk into `block_len`-sized blocks,
    then RRNS-encode each block.
    """
    digits = to_base4(seq)
    # drop any partial final block shorter than block_len
    blocks = [digits[i : i + block_len]
              for i in range(0, len(digits), block_len)
              if len(digits[i : i + block_len]) == block_len]
    return [rrns_encode_block(b, moduli) for b in blocks]


# --- load & preview data ------------------------------------------------------
segments = read_fasta_sequences("sample.fasta")
print(f"Loaded {len(segments)} segments")

original = segments[0]
print("Original (first 80 bp):", textwrap.shorten(original, width=80))


# --- simulate IDS errors ------------------------------------------------------
corrupted = introduce_ids_errors(original)
print("Corrupted (first 80 bp):", textwrap.shorten(corrupted, width=80))


# --- RRNS encode a prefix -----------------------------------------------------
encoded_blocks = rrns_encode_sequence(corrupted[:500])
print("First RRNS block residues:", encoded_blocks[0])


# --- multi-read generation (immutable default rates) --------------------------
def generate_multi_reads(
    sequence: str,
    num_reads: int = 5,
    rates: dict | None = None
) -> list[str]:
    """
    Return `num_reads` corrupted copies of `sequence`.

    Parameters
    ----------
    sequence : str
        Clean DNA to corrupt.
    num_reads : int
        How many simulated reads to produce.
    rates : dict, optional
        IDS error probabilities; keys 'ins','del','sub'. Defaults to 2% each.
    """
    if rates is None:
        rates = {"ins": 0.02, "del": 0.02, "sub": 0.02}
    return [introduce_ids_errors(sequence, rates) for _ in range(num_reads)]

multi_reads = generate_multi_reads(corrupted[:SEG_LEN], num_reads=10)
for idx, r in enumerate(multi_reads[:3], 1):
    print(f"Read {idx}:", textwrap.shorten(r, width=80))


# --- quick pairwise align -----------------------------------------------------
def align_reads_pairwise(reads: list[str]) -> list[str]:
    """
    Align all reads to the first read (global alignment).
    Gaps (‘-’) inserted relative to the template.
    """
    if len(reads) < 2:
        return reads

    aligner       = PairwiseAligner()
    aligner.mode  = "global"
    template      = reads[0]
    aligned_reads = [template]

    for read in reads[1:]:
        aln = aligner.align(template, read)[0]
        aligned_reads.append(aln.target)
    return aligned_reads

aligned_reads = align_reads_pairwise(multi_reads)
for idx, r in enumerate(aligned_reads[:3], 1):
    print(f"Aligned {idx}:", textwrap.shorten(r, width=80))

# %%
# --- majority vote ------------------------------------------------------------
def majority_vote(aligned_reads: list[str]) -> str:
    """
    Build a consensus sequence by column-wise majority voting.
    Gaps '-' are ignored.
    """
    if not aligned_reads:
        return ""

    length    = len(aligned_reads[0])
    consensus = []
    for i in range(length):
        column = [r[i] for r in aligned_reads if i < len(r) and r[i] != "-"]
        if column:
            common = Counter(column).most_common(1)[0][0]
            consensus.append(common)
    return "".join(consensus)

# %%
# build consensus from the previously aligned reads
reconstructed = majority_vote(aligned_reads).upper()
print("Consensus (80 bp):", textwrap.shorten(reconstructed, width=80))

# similarity to the original segment
sim = SequenceMatcher(None, original[: len(reconstructed)], reconstructed).ratio()
print(f"Similarity to original: {sim:.2%}")

# %%
# --- RRNS decode --------------------------------------------------------------
def rrns_decode_block(residues: list[int], moduli=MODULI) -> int | None:
    """
    Recover X from residues using CRT; return None if residues are inconsistent.
    """
    congr = [(residues[i], moduli[i]) for i in range(len(moduli))]
    try:
        x, _ = solve_congruence(*congr)
        return int(x)
    except ValueError:          # no solution
        return None


def int_to_dna(n: int, length: int = BLOCK_LEN) -> str:
    """Convert integer back to fixed-length DNA (base-4 decoding)."""
    digits = [(n >> (2 * k)) & 3 for k in range(length)][::-1]
    return "".join(INV_MAP[d] for d in digits)

# %%
# decode the first RRNS block generated earlier
decoded_int = rrns_decode_block(encoded_blocks[0])
decoded_dna = int_to_dna(decoded_int) if decoded_int is not None else "ERR"

print("Decoded DNA block :", decoded_dna)
print("Original 8 bp    :", original[:BLOCK_LEN])

# %%
# 1) Load and segment FASTA
segments = read_fasta_sequences("sample.fasta", segment_len=SEG_LEN)
print(f"📦  Total segments = {len(segments)}")
print("🧬  Example segment:", textwrap.shorten(segments[0], width=80))

# 2) RRNS-encode the clean segment
encoded_blocks = rrns_encode_sequence(segments[0])
print(f"\n🔐  RRNS encoding complete → {len(encoded_blocks)} blocks")
print("First block residues:", encoded_blocks[0])

# %%
# 3) Generate corrupted multi-reads and build consensus
segment     = segments[0]
multi_reads = generate_multi_reads(segment, num_reads=5)
aligned     = align_reads_pairwise(multi_reads)
consensus   = majority_vote(aligned)

print("\n📍 Original segment :", textwrap.shorten(segment, width=80))
print("🔁 Consensus       :", textwrap.shorten(consensus, width=80))

# %%
from difflib import SequenceMatcher

# 4) Marker helpers
LONG_START_MARKER = "ACGTACGTACGT"
LONG_END_MARKER   = "GTACGTACGTAC"

def add_markers(segment: str,
                start_marker: str = LONG_START_MARKER,
                end_marker  : str = LONG_END_MARKER) -> str:
    return f"{start_marker}{segment}{end_marker}"


def validate_marker_strict(seq: str,
                           start_marker: str = LONG_START_MARKER,
                           end_marker  : str = LONG_END_MARKER) -> bool:
    seq = seq.upper()
    return seq.startswith(start_marker) and seq.endswith(end_marker)

def similarity(a: str, b: str) -> float:
    """Return SequenceMatcher ratio in [0,1]."""
    return SequenceMatcher(None, a, b).ratio()


def validate_marker_fuzzy(sequence: str,
                          start_marker: str = LONG_START_MARKER,
                          end_marker  : str = LONG_END_MARKER,
                          threshold: float = 0.85) -> bool:
    seq = sequence.upper()
    start = seq[:len(start_marker)]
    end   = seq[-len(end_marker):]
    return (
        similarity(start, start_marker) >= threshold and
        similarity(end,   end_marker)   >= threshold
    )

# %%
# 4a) Test marker protection end-to-end
marked         = add_markers(segment)
corrupted_mark = introduce_ids_errors(marked)
print("\n📎 Marked + corrupted:", textwrap.shorten(corrupted_mark, width=80))
print("✅ Strict valid? ", validate_marker_strict(corrupted_mark))
print("✅ Fuzzy valid?  ", validate_marker_fuzzy(corrupted_mark))

# %%
def test_fuzzy_marker_robustness(
    segments: list[str],
    num_samples: int = 1000,
    threshold: float = 0.85,
) -> None:
    """
    Randomly corrupt marker‐protected segments and report
    the fraction that still passes fuzzy validation.
    """
    detected = 0
    # make sure we don’t exceed the list
    sample_list = segments[:min(num_samples, len(segments))]
    for seg in sample_list:
        marked    = add_markers(seg)                       # attach markers
        corrupted = introduce_ids_errors(marked)           # corrupt
        # use default start/end markers, override threshold
        if validate_marker_fuzzy(
            corrupted,
            start_marker=LONG_START_MARKER,
            end_marker=LONG_END_MARKER,
            threshold=threshold
        ):
            detected += 1

    total = len(sample_list)
    pct   = 100 * detected / total if total else 0.0
    print(
        f"🧪  Fuzzy marker survival: {detected}/{total} "
        f"({pct:.2f}% at thr={threshold})"
    )

# %%
# 1) multi-read similarity scoring (re-uses `similarity` helper)
def score_multi_reads(
    reads: list[str],
    reference: str,
    top_n: int = 3
) -> list[str]:
    """
    Rank reads by similarity to reference; return the best `top_n`.
    """
    # reuse the same `similarity` helper
    ranked = sorted(
        reads,
        key=lambda r: similarity(r, reference),
        reverse=True
    )
    return ranked[:top_n]


# ────────────────────────────────────────────────────────────────────────────
# Demo of top-N scoring + consensus + metrics
# ------------------------------------------------------------------------------

segment     = segments[0]
multi_reads = generate_multi_reads(segment, num_reads=10)
top_reads   = score_multi_reads(multi_reads, segment, top_n=3)

print("📍 Original:", textwrap.shorten(segment, width=80))
print("\n🔎 Top-3 reads (by similarity):")
for i, r in enumerate(top_reads, 1):
    print(f" Read {i}:", textwrap.shorten(r, width=80))

# 2) align → majority vote → consensus
aligned   = align_reads_pairwise(top_reads)
consensus = majority_vote(aligned)

# 3) evaluation metrics -------------------------------------------------------
def edit_distance(a: str, b: str) -> int:
    """Simple Hamming+length diff."""
    return sum(1 for x,y in zip(a,b) if x!=y) + abs(len(a)-len(b))

def normalized_edit_distance(a: str, b: str) -> float:
    """Levenshtein-like normalized to [0,1]."""
    mxd = max(len(a), len(b))
    return edit_distance(a,b)/mxd if mxd else 0.0

def bit_error_rate(original: str, predicted: str) -> float:
    """Fraction of mismatched bases over the longer sequence."""
    mxd = max(len(original), len(predicted))
    if mxd == 0:
        return 0.0
    errors = sum(1 for o,p in zip(original, predicted) if o!=p)
    return errors / mxd

print("\n📊 Metrics on consensus vs. original")
print(f"  • Edit distance : {edit_distance(segment, consensus)}")
print(f"  • Edit rate     : {normalized_edit_distance(segment, consensus):.3f}")
print(f"  • BER           : {bit_error_rate(segment, consensus):.3f}")

# %%
# ==== Cell 22 — MSA helper ================================================
import subprocess
import tempfile
import shutil
from pathlib import Path
from Bio import AlignIO
from Bio.Align import PairwiseAligner

def run_msa(reads: list[str]) -> list[str]:
    """
    Align `reads` with MAFFT if available, otherwise fall back to pairwise aligner.
    Returns a list of gap-padded strings of equal length.
    """
    if shutil.which("mafft"):
        with tempfile.TemporaryDirectory() as tmp:
            in_fasta  = Path(tmp) / "in.fasta"
            out_fasta = Path(tmp) / "out.fasta"

            # write input sequences to FASTA
            with in_fasta.open("w") as fh:
                for i, r in enumerate(reads):
                    fh.write(f">read{i}\n{r}\n")

            # run MAFFT quietly
            cmd = ["mafft", "--auto", "--quiet", str(in_fasta)]
            subprocess.run(cmd, stdout=out_fasta.open("w"), check=True)

            # read aligned output
            aln = AlignIO.read(out_fasta, "fasta")
            return ["".join(rec.seq) for rec in aln]

    # fallback to pairwise alignment if MAFFT not found
    print("⚠️  MAFFT not found - using pairwise alignment")
    return align_reads_pairwise(reads)

# %%
# ==== Cell 23 — re-encode + CRT decode =====================================
def decode_consensus_with_rrns(consensus: str) -> str | None:
    """
    Split consensus into RRNS blocks, compute residues, CRT-decode each block.
    Returns full DNA string on success, None if any block fails.
    """
    # normalize to uppercase
    consensus = consensus.upper()
    orig_len = len(consensus)

    # pad so that length is a multiple of BLOCK_LEN
    rem = orig_len % BLOCK_LEN
    if rem:
        consensus += "A" * (BLOCK_LEN - rem)

    decoded = []
    # process each fixed-size block
    for i in range(0, len(consensus), BLOCK_LEN):
        blk = consensus[i : i + BLOCK_LEN]
        residues = rrns_encode_block(to_base4(blk))
        x = rrns_decode_block(residues)
        if x is None:
            return None  # uncorrectable block
        decoded.append(int_to_dna(x))

    full_decoded = "".join(decoded)
    # strip padding to original length
    return full_decoded[:orig_len]

# %%
# ==== Cell 24 — payload extractor ===========================================
def extract_payload_with_markers(seq: str) -> str | None:
    """
    Locate payload using long markers (fuzzy match). Returns inner DNA or None.
    """
    # always operate on uppercase
    seq = seq.upper()
    # reject if markers aren’t present even fuzzily
    if not validate_marker_fuzzy(
        seq,
        start_marker=LONG_START_MARKER,
        end_marker  =LONG_END_MARKER,
        threshold   =0.85
    ):
        return None
    # strip off the start/end markers
    return seq[len(LONG_START_MARKER) : -len(LONG_END_MARKER)]

# %%
def mrs_filter(reads: list[str], w: int, K: int = 7) -> list[str]:
    """
    Multi-Reads Screening (MRS) per Luo et al.
    Select the top-w most reliable reads out of v by:
      1) computing Q[i,j] = count of base at pos j in all reads (penalty -v if gap)
      2) q[i] = mean(Q[i,:]); select indices of top-w q’s
      3) if tie at the w-th, break ties by evaluating k-mer Q' similarly
    Parameters
    ----------
    reads : list[str]
        List of v aligned reads (all same length).
    w : int
        Number of reads to select.
    K : int, optional (default=7)
        k-mer length for tie-breaking.
    Returns
    -------
    list[str]
        The selected w reads (in original order).
    """
    v = len(reads)
    if v <= w:
        return reads[:]

    k = len(reads[0])
    # 1) build Q matrix
    Q = [[0]*k for _ in range(v)]
    for j in range(k):
        column = [reads[i][j] for i in range(v)]
        counts = Counter(column)
        for i in range(v):
            base = reads[i][j]
            if base == '-':
                Q[i][j] = -v
            else:
                Q[i][j] = counts[base]
    # 2) row means → scores q
    q = [sum(Q[i]) / k for i in range(v)]
    # find the cutoff score
    threshold = sorted(q, reverse=True)[w-1]
    # initial top indices
    top_idxs = [i for i,score in enumerate(q) if score > threshold]
    # those equal to threshold
    ties = [i for i,score in enumerate(q) if score == threshold]
    # need t of the ties to fill w
    need = w - len(top_idxs)
    if need > 0 and ties:
        # build k-mer Q’ for tied indices
        # first build k-mer subsequences
        # sliding windows of length K over each read (ignoring gaps is optional)
        # count occurrences per window‐position
        km = k - K + 1
        Qp = {i: [0]*km for i in ties}
        for pos in range(km):
            # collect each read’s k-mer at pos
            kmers = [reads[i][pos:pos+K] for i in ties]
            counts = Counter(kmers)
            for i,mer in zip(ties, kmers):
                Qp[i][pos] = counts[mer]
        # compute mean q'
        qp = {i: sum(Qp[i])/km for i in ties}
        # sort ties by qp descending and take first `need`
        sel = sorted(qp, key=lambda i: qp[i], reverse=True)[:need]
        top_idxs += sel

    # return reads in the same order as input
    return [reads[i] for i in sorted(top_idxs)]

# %%
# ==== Cell 24 — payload extractor (updated) =================================
def extract_payload_with_markers(
    seq: str,
    threshold: float = 0.75                # lowered default threshold
) -> str | None:
    """
    Locate payload using long markers (fuzzy match). Returns inner DNA or None.
    Uses validate_marker_fuzzy with given threshold.
    """
    # if fuzzy‐match fails, give up
    if not validate_marker_fuzzy(seq, LONG_START_MARKER, LONG_END_MARKER, threshold):
        return None
    # strip off the markers
    return seq[len(LONG_START_MARKER):-len(LONG_END_MARKER)]

# %%
# ==== Cell 25 — pipeline demo (with lenient marker) ========================
def run_pipeline(
    segment: str,
    num_reads: int     = 8,
    mode: str          = "rrns+msa",
    ids_rates: dict    = {"ins":0.02,"del":0.02,"sub":0.02},
) -> dict:
    """
    mode ∈ {'rrns+msa', 'rrns+marker', 'rrns+msa+mrs'}
    Returns dict with keys: success, BER, edit (or reason on failure).
    """
    clean = segment

    # wrap in markers if requested
    if "marker" in mode:
        segment = add_markers(segment)

    # generate reads
    reads = generate_multi_reads(segment, num_reads, ids_rates)

    # MRS pre‐filter if requested
    if mode.endswith("+mrs"):
        aligned_all = run_msa(reads)
        reads       = mrs_filter(aligned_all, w=4, K=7)

    # final alignment & consensus
    aligned = run_msa(reads)
    cons    = majority_vote(aligned)

    # extract payload with fuzzy threshold=0.75
    if "marker" in mode:
        cons = extract_payload_with_markers(cons, threshold=0.75)
        if cons is None:
            return {"success": False, "reason": "marker lost"}

    # CRT decode
    decoded = decode_consensus_with_rrns(cons)
    if decoded is None:
        return {"success": False, "reason": "CRT failure"}

    # metrics
    return {
        "success": True,
        "BER":  bit_error_rate(clean, decoded),
        "edit": normalized_edit_distance(clean, decoded)
    }

# sanity checks again
print(run_pipeline(segments[0], mode="rrns+msa"))
print(run_pipeline(segments[0], mode="rrns+marker"))
print(run_pipeline(segments[0], mode="rrns+msa+mrs"))

# %%
# ==== Cell 26 — sweep, aggregate & plot =====================================
import pandas as pd
import matplotlib.pyplot as plt

def sweep(
    error_rates=(0.02, 0.05, 0.1),
    modes=("rrns+msa","rrns+marker","rrns+msa+mrs"),
    samples=100
) -> pd.DataFrame:
    """
    For each IDS rate and each method, run `run_pipeline` on the first `samples` segments
    and collect only successful BER/edit results into a DataFrame.
    """
    rows = []
    for er in error_rates:
        rate = {"ins": er, "del": er, "sub": er}
        for mode in modes:
            for seg in segments[:samples]:
                res = run_pipeline(seg, num_reads=8, mode=mode, ids_rates=rate)
                if res.get("success"):
                    rows.append({
                        "mode": mode,
                        "err":  er,
                        "BER":  res["BER"],
                        "edit": res["edit"]
                    })
    return pd.DataFrame(rows)

# 1) Run the sweep
df = sweep(error_rates=(0.02, 0.05), samples=50)

# 2) Aggregate mean ± std of BER for each mode & error rate
summary = (
    df
    .groupby(["mode","err"])
    .BER
    .agg(mean="mean", std="std", count="count")
    .reset_index()
)

# 3) Plot mean BER ±1σ error bars
fig, ax = plt.subplots(figsize=(6,4))
for mode, sub in summary.groupby("mode"):
    sub = sub.sort_values("err")
    ax.errorbar(
        sub["err"],
        sub["mean"],
        yerr=sub["std"],
        marker="o",
        label=mode,
        capsize=3
    )

ax.set_xlabel("IDS error rate")
ax.set_ylabel("Mean BER ± 1σ")
ax.set_title("Comparison of RRNS-based methods")
ax.legend()
plt.tight_layout()
plt.show()

# %%
# ==== Cell 27 — full sweep & final plot =====================================
import pandas as pd
import matplotlib.pyplot as plt

# 1) Run the sweep on 100 segments
df_full = sweep(
    error_rates=(0.02, 0.05, 0.10),
    modes=("rrns+msa","rrns+marker","rrns+msa+mrs"),
    samples=100
)

# 2) Aggregate
summary_full = (
    df_full
    .groupby(["mode","err"])
    .BER.agg(["mean","std"])
    .reset_index()
)

# 3) Plot
fig, ax = plt.subplots(figsize=(6,4))
for mode, sub in summary_full.groupby("mode"):
    sub = sub.sort_values("err")
    ax.errorbar(
        sub["err"], sub["mean"], yerr=sub["std"],
        marker="o", capsize=3, label=mode
    )
ax.set_xlabel("IDS probability")
ax.set_ylabel("Mean BER ± 1σ")
ax.set_title("Final RRNS Performance (BL=12, MOD=[7,11,13,17,19])")
ax.legend()
plt.tight_layout()
plt.show()

# %%
# ==== Cell X — parameter sweep for BLOCK_LEN & MODULI =================================

import pandas as pd

# 1) define the parameter grid you want to test
block_lengths = [8, 10, 12]
moduli_sets   = [
    
    [5, 7, 11, 13, 17],      # original
    [3, 5, 7, 11, 13],       # alt 5 modüllü set
    [7, 11, 13, 17, 19],     # başka bir varyasyon
]
error_rates = [0.02, 0.05]

results = []

# 2) sweep over GRID
for bl in block_lengths:
    for mods in moduli_sets:
        # override globals
        BLOCK_LEN = bl
        MODULI    = mods

        for er in error_rates:
            rates = {"ins": er, "del": er, "sub": er}

            # run ONLY rrns+msa for now
            res = run_pipeline(
                segments[0],
                num_reads=8,
                mode="rrns+msa",
                ids_rates=rates
            )
            if res.get("success"):
                results.append({
                    "BLOCK_LEN": bl,
                    "MODULI":    ",".join(map(str, mods)),
                    "err":       er,
                    "BER":       res["BER"],
                    "edit":      res["edit"],
                })

# 3) collect into DataFrame and display
df_params = pd.DataFrame(results)
display(df_params.pivot_table(
    index=["BLOCK_LEN","MODULI"],
    columns="err",
    values="BER",
    aggfunc="mean"
))

# %%
# ==== Cell X+1 — full parameter sweep across methods ========================
import pandas as pd

# same grid
block_lengths = [8, 10, 12]
moduli_sets   = [
    [5, 7, 11, 13, 17],
    [3, 5, 7, 11, 13],
    [7, 11, 13, 17, 19],
]
error_rates = [0.02, 0.05]
modes       = ["rrns+msa", "rrns+marker", "rrns+msa+mrs"]

results = []

for bl in block_lengths:
    for mods in moduli_sets:
        # override the constants
        BLOCK_LEN = bl
        MODULI    = mods

        for er in error_rates:
            rates = {"ins": er, "del": er, "sub": er}

            for mode in modes:
                res = run_pipeline(
                    segments[0],
                    num_reads=8,
                    mode=mode,
                    ids_rates=rates
                )
                # only record successful runs
                if res.get("success"):
                    results.append({
                        "BLOCK_LEN": bl,
                        "MODULI":    ",".join(map(str, mods)),
                        "mode":      mode,
                        "err":       er,
                        "BER":       res["BER"],
                        "edit":      res["edit"],
                    })

# aggregate and pivot
df_full = pd.DataFrame(results)
pivot = df_full.pivot_table(
    index=["BLOCK_LEN","MODULI","mode"],
    columns="err",
    values="BER",
    aggfunc="mean"
)
display(pivot)


