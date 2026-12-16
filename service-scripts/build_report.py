#!/usr/bin/env python3
"""Build the single-page HTML report for a CEPI-PPI job.

    build_report config.json              # the job case
    build_report --data report_data.json  # a bundle that is already built
    build_report                          # as above, defaulting to ./report_data.json

The job case reads what predict_ppi wrote into the output directory plus the two
input FASTAs named in config.json, assembles the data bundle the report consumes,
and substitutes it into the template. predict_ppi itself needs no change.

The --data case is the design-prototype path: the bundle is supplied, nothing is
read from a job, and the template is taken from the working directory unless
--template says otherwise. `python3 build_report.py` in the prototype directory
behaves exactly as it did before this script moved into the module.

Sequence names come from the FASTAs rather than from the `ids` column of the
output. That column is built as `<name1>_<name2>` and BV-BRC feature ids contain
underscores themselves (`511145.12.peg.648_511145.12.peg.246` has no recoverable
split point), so sequences are matched back by their text instead -- the same
approach ppi_report.py took.

Attention, when present, is read from a `*_attention.json` sidecar beside the
other outputs. Expected shape, with per-pair keys overriding the top level:

    {
      "n_layers": 6, "n_heads": 20, "bin_a": 2, "bin_b": 6,
      "direction": "mean",
      "pairs": {
        "<ids value from the output>": {
          "summary": [[...]],              # n_layers x n_heads, every head
          "maps":    {"L5H3": [...]},      # only the heads carried in the page
          "marginals": {"L5H3": {"a": [...], "b": [...]}}   # optional
        }
      }
    }

The sidecar does not exist yet; until it does the report shows its attention
section as unavailable rather than inventing anything.
"""

import argparse
import ast
import csv
import datetime
import glob
import json
import os
import re
import sys
from html import escape as _escape

# The encoder takes 1024 tokens, covering both sequences plus <cls> and two
# <eos>. predict_ppi defines the same number in filter_long_examples.
TOKEN_LIMIT = 1024
CONTROL_TOKENS = 3

#
# Attention: OFF. The report no longer draws it, so nothing is attached to the
# bundle even when a run left a sidecar behind -- an older job directory still
# has one, and carrying tens of megabytes into a page that will not open it
# would be worse than useless.
#
# The reading and checking code below is untouched. Set this to True, and
# ATTENTION_ENABLED in the template, to bring the section back.
#
ATTACH_ATTENTION = False

# csv fields hold a whole sequence and two per-residue vectors; the default
# 128 KiB limit is reached by a pair of ~1200-residue proteins.
csv.field_size_limit(min(2**31 - 1, sys.maxsize))

HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="generator" content="BV-BRC CEPI-PPI interface report">
<title>Interface Prediction Report</title>
<style>
  :root { color-scheme: light; }
  html, body { margin: 0; }
  img { max-width: 100%; }
  [hidden] { display: none !important; }
</style>
</head>
<body>
"""
TAIL = "\n</body>\n</html>\n"

# What each output file holds, for the Files section. Keyed by the suffix
# predict_ppi appends after its timestamp.
FILE_DESCRIPTIONS = [
    ("_class_labels.txt",
     "Per pair: pair id, both sequences, per-residue probability, and a 0/1 "
     "flag for whether each residue is predicted interacting at the job "
     "threshold.", "TSV"),
    ("_inference_results.tsv",
     "Per pair: both sequences and the per-residue probability for each, plus "
     "the zero-filled ground-truth columns and their counts.", "TSV"),
    ("_sequence_ids.txt",
     "Pair id against the two input sequences it was built from.", "TSV"),
    ("_attention.json",
     "Per pair: cross-chain attention, reduced and binned, for every layer and "
     "head.", "JSON"),
    ("_skipped_pairs.tsv",
     "Pairs that were submitted but not scored, with the reason. Empty when "
     "every pair was scored.", "TSV"),
]


# ---------------------------------------------------------------- inputs


def read_fasta(path):
    """[(id, description, sequence)] in file order.

    The id is the header up to the first whitespace; the description is
    whatever followed it, carried verbatim. Nothing else about a protein is
    knowable from a FASTA record without a lookup the service cannot assume.
    """
    pid, desc, buf, out = None, "", [], []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if pid is not None:
                    out.append((pid, desc, "".join(buf)))
                head = line[1:].strip()
                pid, _, desc = head.partition(" ")
                desc, buf = desc.strip(), []
            elif line:
                buf.append(line.strip())
    if pid is not None:
        out.append((pid, desc, "".join(buf)))
    return out


def name_index(records):
    """sequence text -> record, first occurrence wins.

    Returns (index, n_duplicates). Two records carrying the same sequence are
    indistinguishable downstream, because the model scored the sequence and not
    the name, so the report says so rather than silently picking one.
    """
    idx, dups = {}, 0
    for rec in records:
        if rec[2] in idx:
            dups += 1
        else:
            idx[rec[2]] = rec
    return idx, dups


def first_wins(records):
    """FASTA id -> record, first occurrence kept. Returns (index, n_repeats)."""
    idx, dups = {}, 0
    for rec in records:
        if rec[0] in idx:
            dups += 1
        else:
            idx[rec[0]] = rec
    return idx, dups


def newest(outdir, suffix):
    hits = sorted(glob.glob(os.path.join(outdir, "*" + suffix)))
    return hits[-1] if hits else None


def run_timestamp(path):
    """ISO-8601 UTC from the `YYYY_MMDD_HHMM` prefix predict_ppi puts on its
    output files, which is when the prediction step ran.

    The report stamps every download filename with this and prints it as the
    submitted time, so it has to be a string the browser's Date can parse. An
    unrecognised prefix yields the current time rather than something the page
    would render as NaN.
    """
    m = re.match(r"(\d{4})_(\d{2})(\d{2})_(\d{2})(\d{2})", os.path.basename(path or ""))
    if m:
        y, mo, d, h, mi = (int(x) for x in m.groups())
        try:
            return datetime.datetime(y, mo, d, h, mi).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
    # utcnow() is deprecated from Python 3.12 and the conda env may be newer
    # than the one this was written against.
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- chains


def parse_offset(pid, seq):
    """Start position when the id states a `/start-end` range, else None.

    The model never sees a numbering offset, so the only place one can come
    from is the submitted header. A range that disagrees with the sequence
    length is ignored: numbering the report cannot trust is worse than numbering
    from 1 and saying so.
    """
    m = re.search(r"/(\d+)-(\d+)$", pid)
    if not m:
        return None
    start, end = int(m.group(1)), int(m.group(2))
    if end - start + 1 != len(seq):
        print("build_report: %s declares %d-%d but carries %d aa; numbering from 1"
              % (pid, start, end, len(seq)), file=sys.stderr)
        return None
    return start


def chain(rec, seq, probs, fallback_id):
    """One chain of a pair as the report is allowed to see it."""
    pid, desc = (rec[0], rec[1]) if rec else (fallback_id, "")
    out = {"id": pid, "description": desc, "seq": seq, "probs": probs}
    off = parse_offset(pid, seq)
    if off is not None:
        out["offset"] = off
    return out


# ---------------------------------------------------------------- scored pairs


def load_scored(path):
    """Rows of the class-labels file, which carries ids, both sequences and
    both probability vectors.

    The report recomputes the interface call from its own threshold control, so
    the Classes columns are read past: the probabilities are the input.
    """
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            try:
                l1 = ast.literal_eval(row["Labels1"])
                l2 = ast.literal_eval(row["Labels2"])
            except (ValueError, SyntaxError, KeyError) as e:
                print("build_report: skipping unparseable row %s: %s"
                      % (row.get("ids", "?"), e), file=sys.stderr)
                continue
            if not l1 and not l2:
                continue
            rows.append({"ids": (row.get("ids") or "").strip(),
                         "n1": (row.get("Name1") or "").strip(),
                         "n2": (row.get("Name2") or "").strip(),
                         "s1": row["Prot1"], "s2": row["Prot2"],
                         "l1": list(l1), "l2": list(l2)})
    return rows


def load_skipped(path):
    """Pairs predict_ppi held back, as it recorded them.

    Returns None when the file is absent, which is not the same as an empty
    list: absent means this run came from a pipeline that did not check, so the
    report falls back to working out what is missing by comparison. An empty
    file is a positive statement that every pair was scored.
    """
    if not path or not os.path.exists(path):
        return None
    out = []
    try:
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                a = (row.get("name1") or "").strip()
                b = (row.get("name2") or "").strip()
                ids = (row.get("ids") or "").strip()
                try:
                    tokens = int(row.get("tokens") or 0)
                except ValueError:
                    tokens = 0
                out.append({
                    "pair_id": ids or ("%s + %s" % (a, b)),
                    "a_id": a or ids or "query",
                    "b_id": b or ids or "target",
                    "tokens": tokens,
                    "reason": (row.get("reason") or "not scored").strip(),
                })
    except OSError as e:
        print("build_report: ignoring unreadable skipped-pairs file %s: %s"
              % (path, e), file=sys.stderr)
        return None
    return out


def load_attention(path):
    """The attention sidecar, or None. Shape is documented in the module
    docstring; anything unreadable is reported and then ignored, because the
    predictions are the product and a missing figure must not cost them."""
    if not path:
        return None
    try:
        with open(path) as fh:
            block = json.load(fh)
    except (OSError, ValueError) as e:
        print("build_report: ignoring unreadable attention sidecar %s: %s"
              % (path, e), file=sys.stderr)
        return None
    if not isinstance(block, dict) or "pairs" not in block:
        print("build_report: attention sidecar %s has no 'pairs' key; ignoring"
              % path, file=sys.stderr)
        return None
    return block


def attention_for(sidecar, ids, len_a, len_b):
    """The attention block for one pair, in the shape the report reads.

    Pair ids are unique by construction -- predict_ppi prefixes each with the
    pair's position in the query x target product -- so a lookup by id returns
    the record for that pair and no other.

    The size is checked anyway, because being handed another pair's attention is
    not a failure anything downstream could see: the figure would draw, label
    its axes from this pair's residues, and fill them with numbers describing
    different sequences. Every map has to be exactly
    ceil(len_a / bin_a) * ceil(len_b / bin_b) cells; a block that does not fit
    is dropped and the report shows attention as unavailable for that pair,
    which is true and is the safe way to be wrong.
    """
    if not sidecar:
        return None
    per = sidecar.get("pairs", {}).get(ids)
    if not per or "summary" not in per:
        return None

    out = {k: sidecar[k] for k in ("n_layers", "n_heads", "bin_a", "bin_b",
                                  "direction") if k in sidecar}
    out.update(per)

    bin_a, bin_b = out.get("bin_a"), out.get("bin_b")
    if not bin_a or not bin_b:
        print("build_report: attention for %s has no bin sizes; dropping it"
              % ids, file=sys.stderr)
        return None

    want = -(-len_a // bin_a) * (-(-len_b // bin_b))
    bad = [k for k, v in (out.get("maps") or {}).items() if len(v) != want]
    if bad:
        print("build_report: attention for %s does not fit this pair (%s has %d "
              "cells, %d aa x %d aa at %dx%d needs %d); dropping it"
              % (ids, bad[0], len(out["maps"][bad[0]]), len_a, len_b,
                 bin_a, bin_b, want), file=sys.stderr)
        return None
    return out


# ---------------------------------------------------------------- bundle


def build_bundle(outdir, query_file, target_file, threshold, model, model_run,
                 job_name, seq_type):
    queries = read_fasta(query_file)
    targets = read_fasta(target_file)
    qidx, qdups = name_index(queries)
    tidx, tdups = name_index(targets)

    class_labels = newest(outdir, "_class_labels.txt")
    if class_labels is None:
        raise SystemExit("build_report: no *_class_labels.txt in %s; nothing to "
                         "report on" % outdir)
    sidecar = (load_attention(newest(outdir, "_attention.json"))
               if ATTACH_ATTENTION else None)

    scored = load_scored(class_labels)

    # Name1/Name2 name the FASTA records the pair was built from, so the lookup
    # is exact. Matching on the sequence text is the fallback for output written
    # before those columns existed; it is ambiguous whenever two records share a
    # sequence, and it fails outright on a sequence containing a residue outside
    # the model's vocabulary, because the text in the results file is rebuilt
    # from the tokens and such a residue comes back as "X".
    # First occurrence wins, as the sequence index does, and repeats are counted.
    # Two records can share a FASTA id -- concatenating two files is enough to do
    # it -- and then the name identifies a record no better than the sequence
    # does, so the report has to say so rather than quietly take one of them.
    qname, qnamedups = first_wins(queries)
    tname, tnamedups = first_wins(targets)

    pairs, seen, unresolved, by_sequence = [], set(), 0, 0
    for i, row in enumerate(scored, start=1):
        qrec = qname.get(row["n1"]) if row["n1"] else None
        trec = tname.get(row["n2"]) if row["n2"] else None
        if qrec is None or trec is None:
            fallback_q, fallback_t = qidx.get(row["s1"]), tidx.get(row["s2"])
            if qrec is None and fallback_q is not None:
                qrec = fallback_q
                by_sequence += 1
            if trec is None and fallback_t is not None:
                trec = fallback_t
                by_sequence += 1
        if qrec is None or trec is None:
            unresolved += 1
        a = chain(qrec, row["s1"], row["l1"], row["ids"] or "query")
        b = chain(trec, row["s2"], row["l2"], row["ids"] or "target")
        p = {
            # pair_id is the report's own handle: it is short, it is safe in a
            # filename, and it stays put. job_id is the value in the `ids` column
            # of every output file, which is what a reader needs to cross-refer
            # a panel in this report to a row in the TSVs. Both are carried,
            # because they answer different questions.
            "pair_id": "pair_%03d" % i,
            "label": "%s vs %s" % (a["id"], b["id"]),
            "a": a, "b": b,
            "tokens": len(row["s1"]) + len(row["s2"]) + CONTROL_TOKENS,
        }
        if row["ids"]:
            p["job_id"] = row["ids"]
        att = attention_for(sidecar, row["ids"], len(row["s1"]), len(row["s2"]))
        if att:
            p["attention"] = att
        pairs.append(p)
        seen.add((row["s1"], row["s2"]))

    # What was not scored, and why. predict_ppi writes this directly, so when
    # the file is there it is taken as the answer -- it knows the real reason
    # and the report does not.
    skipped = load_skipped(newest(outdir, "_skipped_pairs.tsv"))

    if skipped is None:
        # Older output with no such file. Every query is paired against every
        # target, so a submitted pair missing from the results was dropped
        # somewhere between submission and scoring. The over-length ones are
        # named as such because that is the one cause the report can establish
        # from the inputs alone; the rest are reported as absent rather than
        # given a cause they have not earned.
        skipped = []
        for qid, _qd, qs in queries:
            for tid, _td, ts in targets:
                if (qs, ts) in seen:
                    continue
                tok = len(qs) + len(ts) + CONTROL_TOKENS
                skipped.append({
                    "pair_id": "%s + %s" % (qid, tid),
                    "a_id": qid, "b_id": tid, "tokens": tok,
                    "reason": ("over the %d-token model limit" % TOKEN_LIMIT
                               if tok > TOKEN_LIMIT
                               else "not present in the prediction output"),
                })

    notes = []
    if unresolved:
        notes.append("%d scored pair(s) could not be matched back to a record in "
                     "the input FASTAs and carry their raw pair id." % unresolved)
    if (qdups or tdups) and by_sequence:
        # Only worth saying when a name actually had to be recovered from the
        # sequence text. With Name1/Name2 present the duplicate is harmless: the
        # right record is found by name whether or not another record repeats
        # its sequence.
        notes.append("%d input record(s) repeat a sequence that appears earlier in "
                     "the same file, and this run did not record which record each "
                     "pair came from, so only the first name of each is shown."
                     % (qdups + tdups))
    if qnamedups or tnamedups:
        # A repeated id is worse than a repeated sequence, because it defeats
        # the name lookup as well: nothing in the output can then say which of
        # the two records a pair was built from.
        notes.append("%d input record(s) repeat an identifier used earlier in the "
                     "same file. An identifier that is not unique cannot say which "
                     "record a pair came from, so the first of each is used here. "
                     "Give every record a distinct identifier to remove the "
                     "ambiguity." % (qnamedups + tnamedups))

    return {
        "run": {
            "job_name": job_name,
            "submitted": run_timestamp(class_labels),
            "model": model,
            "model_run": model_run,
            "seq_type": str(seq_type),
            "default_threshold": threshold,
            "token_limit": TOKEN_LIMIT,
            # So the page can state the limit the way a submitter meets it --
            # as a combined sequence length -- without knowing how the encoder
            # wraps a pair.
            "control_tokens": CONTROL_TOKENS,
            "max_combined_len": TOKEN_LIMIT - CONTROL_TOKENS,
            "pairs_submitted": len(queries) * len(targets),
            "pairs_scored": len(pairs),
        },
        "synthetic": False,
        "provenance": "",
        "attention": None,          # carried per pair; see attention_for
        "pairs": pairs,
        "skipped": skipped,
        "notes": notes,
        "files": collect_files(outdir, query_file, target_file),
    }


def collect_files(outdir, query_file, target_file):
    """The job's files, for the Files section: what predict_ppi wrote plus the
    two FASTAs it read. Only files actually on disk are listed."""
    out = []
    for suffix, desc, kind in FILE_DESCRIPTIONS:
        path = newest(outdir, suffix)
        if path:
            out.append({"name": os.path.basename(path), "kind": kind,
                        "bytes": os.path.getsize(path), "desc": desc,
                        "role": "output"})
    for path, desc in ((query_file, "Query sequences as submitted."),
                       (target_file, "Target sequences as submitted.")):
        if path and os.path.exists(path):
            out.append({"name": os.path.basename(path), "kind": "FASTA",
                        "bytes": os.path.getsize(path), "desc": desc,
                        "role": "input"})
    return out


# ---------------------------------------------------------------- render


TEMPLATE_NAME = "ppi_report_template.html"


def template_candidates():
    """Where the template might be, best first.

    Normally it sits beside this script: the wrapper the Makefile generates runs
    the script out of `$KB_TOP/modules/CEPI-PPI/service-scripts/`, where the
    template is checked in next to it. The rest are for the other layouts the
    deploy can produce -- `deploy-local-tools` copies the script into
    `$TARGET/pybin` and the template along with it, and `deploy-service-scripts`
    comes from Makefile.common, outside this repository, so its layout cannot be
    checked from here. Looking in a few plausible places costs nothing and
    beats a report that fails to build because a file moved.

    `template.html` in the working directory is last, and is what lets the
    design sandbox keep working with no arguments.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    out = [os.path.join(here, TEMPLATE_NAME),
           os.path.join(here, os.pardir, "service-scripts", TEMPLATE_NAME),
           os.path.join(here, os.pardir, "pybin", TEMPLATE_NAME)]

    kb_top = os.environ.get("KB_TOP")
    if kb_top:
        out.append(os.path.join(kb_top, "modules", "CEPI-PPI", "service-scripts",
                                TEMPLATE_NAME))
        out.append(os.path.join(kb_top, "pybin", TEMPLATE_NAME))

    out.append(TEMPLATE_NAME)
    out.append("template.html")
    return out


def find_template(explicit):
    if explicit:
        return explicit
    tried = []
    for path in template_candidates():
        full = os.path.normpath(path)
        if os.path.exists(full):
            return full
        tried.append(full)
    raise SystemExit("build_report: cannot find %s. Looked in:\n  %s\n"
                     "Pass --template to say where it is."
                     % (TEMPLATE_NAME, "\n  ".join(tried)))


NOTHING_STYLE = """
body { font-family: Arial, "Helvetica Neue", Helvetica, "Liberation Sans", sans-serif;
       color: #27333a; margin: 3rem auto; max-width: 46rem; padding: 0 1.25rem;
       line-height: 1.6; }
h1 { font-size: 1.6rem; font-weight: 600; margin-bottom: .3rem; }
.sub { color: #65757f; margin-top: 0; }
.notice { background: #fbf7e8; border-left: 4px solid #d8b13a; padding: .85rem 1.1rem;
          margin: 1.6rem 0; }
table { border-collapse: collapse; width: 100%; font-size: .92rem; margin-top: 1.2rem; }
th { text-align: left; font-size: .72rem; letter-spacing: .08em; text-transform: uppercase;
     color: #65757f; border-bottom: 1px solid #c9d2d8; padding: .4rem .7rem .4rem 0; }
td { padding: .45rem .7rem .45rem 0; border-bottom: 1px solid #eceff1;
     font-family: Menlo, Consolas, "DejaVu Sans Mono", "Courier New", monospace; }
td.r { text-align: right; }
.k { color: #65757f; }
"""


def render_nothing_scored(bundle):
    """A short page for a job where no pair could be scored.

    The full report renders one pair at a time and has nothing to show without
    one, so this stands in. It is the case where every submitted pair was over
    the token limit, and the thing the reader needs is which pairs and why.
    """
    esc = _escape
    run = bundle["run"]
    rows = []
    for s in bundle.get("skipped", []):
        # The pair id as the output files spell it, so a row here can be found in
        # the skipped-pairs file. Older output has no id and load_skipped falls
        # back to "<a> + <b>", which the first two columns already say.
        pid = str(s.get("pair_id", ""))
        if pid == "%s + %s" % (s.get("a_id", ""), s.get("b_id", "")):
            pid = ""
        rows.append(
            "<tr><td class='k'>%s</td><td>%s</td><td>%s</td>"
            "<td class='r'>%s</td><td class='k'>%s</td></tr>"
            % (esc(pid), esc(str(s.get("a_id", ""))), esc(str(s.get("b_id", ""))),
               esc(str(s.get("tokens", ""))), esc(str(s.get("reason", "")))))

    files = "".join(
        "<tr><td>%s</td><td class='k'>%s</td></tr>"
        % (esc(f["name"]), esc(f["desc"])) for f in bundle.get("files", []))

    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>Protein-Protein Interface Report</title>\n<style>%s</style>\n"
        "</head>\n<body>\n"
        "<h1>Predicted interface residues</h1>\n"
        "<p class=\"sub\">%s &middot; submitted %s</p>\n"
        "<div class=\"notice\"><strong>No pair was scored.</strong> "
        "Every submitted pair was held back before the model ran, so there are "
        "no per-residue predictions in this job. The reasons are below. This is "
        "an input that did not fit, not a failure of the run.</div>\n"
        "<h2 style=\"font-size:1.05rem\">Pairs not scored</h2>\n"
        "<table><tr><th>Pair id</th><th>Query</th><th>Target</th><th>Tokens</th>"
        "<th>Reason</th></tr>"
        "%s</table>\n"
        "<p class=\"sub\" style=\"margin-top:1.4rem\">The encoder takes %d tokens, "
        "which is both sequences plus three control tokens &mdash; so the longest "
        "pair that fits is %d residues across the two chains. Submitting the domain "
        "of interest rather than the full chain is the usual way through; keep a "
        "<code>/start-end</code> suffix on the FASTA id and the report will number "
        "residues in full-length positions.</p>\n"
        "<h2 style=\"font-size:1.05rem\">Job files</h2>\n"
        "<table><tr><th>File</th><th>Contents</th></tr>%s</table>\n"
        "</body>\n</html>\n"
        % (NOTHING_STYLE, esc(str(run.get("job_name", ""))),
           esc(str(run.get("submitted", ""))), "".join(rows),
           TOKEN_LIMIT, TOKEN_LIMIT - CONTROL_TOKENS, files))


def script_safe(bundle_json):
    """JSON that cannot break out of the <script> element it is embedded in.

    An HTML parser does not read the contents of a script element as JSON; it
    scans for the first "</script" and ends the element there. Every string in
    the bundle comes from the job -- FASTA identifiers and descriptions most of
    all, which whoever submitted the job wrote -- so a header reading

        >prot</script><img src=x onerror=...>

    would close the data block early and leave the rest of the page to be parsed
    as markup. Escaping "<" as \\u003c removes the character the parser looks
    for. JSON decodes \\u003c back to "<", so no value changes; the same escape
    also disposes of "<!--", which puts the parser into a different state with
    the same consequence.

    U+2028 and U+2029 are legal inside a JSON string but were line terminators
    in JavaScript before ES2019, so they are escaped too; they cost nothing and
    an old browser would otherwise see a syntax error.
    """
    return (bundle_json.replace("<", "\\u003c")
                       .replace(">", "\\u003e")
                       .replace(" ", "\\u2028")
                       .replace(" ", "\\u2029"))


def render(bundle_json, template_path):
    with open(template_path, encoding="utf-8") as fh:
        tpl = fh.read()
    if "__DATA__" not in tpl:
        raise SystemExit("%s has no __DATA__ placeholder" % template_path)
    html = HEAD + tpl.replace("__DATA__", script_safe(bundle_json)) + TAIL
    if "__DATA__" in html:
        raise SystemExit("placeholder survived substitution")
    # One opening script tag and one closing one: if a value had broken out, the
    # counts would differ and the page would be live markup from that point on.
    if html.count("<script") != html.count("</script"):
        raise SystemExit("build_report: the bundle broke out of the script "
                         "element; refusing to write the report")
    return html


# ---------------------------------------------------------------- cli


def parse_args(argv):
    p = argparse.ArgumentParser(
        prog="build_report",
        description="Build the HTML interface report for a CEPI-PPI job.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("config", nargs="?",
                   help="predict_ppi config.json; supplies the output directory, "
                        "the two input FASTAs, the threshold and the model")
    p.add_argument("--data", help="a bundle that is already built; skips every "
                                  "job file and renders this instead")
    p.add_argument("--output-dir", help="directory holding the predict_ppi output "
                                        "(overrides the config)")
    p.add_argument("--query", help="query FASTA (overrides the config)")
    p.add_argument("--target", help="target FASTA (overrides the config)")
    p.add_argument("--threshold", type=float,
                   help="interface probability cutoff used for the run "
                        "(overrides the config)")
    p.add_argument("--model", help="model description for the Run table")
    p.add_argument("--template", help="report template "
                                      "(default: ppi_report_template.html beside "
                                      "this script, else ./template.html)")
    p.add_argument("--bundle-out", help="also write the assembled bundle here")
    p.add_argument("-o", "--outfile",
                   help="report path (default: <output-dir>/<prefix>_interface_report.html)")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="do not print the report path on success")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])
    template_path = find_template(args.template)

    # --- bundle supplied: the prototype path, nothing read from a job --------
    if args.data or not (args.config or args.output_dir):
        data_path = args.data or "report_data.json"
        raw = open(data_path, encoding="utf-8").read()
        json.loads(raw)                      # fail loudly on a malformed bundle
        html = render(raw, template_path)
        dest = args.outfile or "ppi_report.html"
        with open(dest, "w", encoding="utf-8") as fh:
            fh.write(html)
        if not args.quiet:
            print("build_report: wrote %s  (%s bytes)"
                  % (dest, format(len(html.encode("utf-8")), ",")))
        return 0

    # --- job case -----------------------------------------------------------
    outdir = args.output_dir
    query_file, target_file = args.query, args.target
    threshold, model = args.threshold, args.model
    model_run, job_name, seq_type = "unspecified", "unspecified", 2

    if args.config:
        with open(args.config) as fh:
            cfg = json.load(fh)
        params = cfg.get("params") or {}
        outdir = outdir or cfg.get("output_data_dir")
        query_file = query_file or cfg.get("query")
        target_file = target_file or cfg.get("target")
        if threshold is None:
            threshold = cfg.get("threshold", params.get("threshold"))
        #
        # normpath first: a model_path written with a trailing slash, which is
        # what tab completion gives, otherwise leaves basename empty and the
        # report says "unspecified" where the checkpoint should be.
        #
        # The directory above the checkpoint is the training run -- paths look
        # like .../2025-02-20_t7_c50_noi_rcompletely_epos_only_f0/checkpoint-8792
        # -- and that name says far more about which model produced the numbers
        # than the checkpoint number alone, so both are reported.
        #
        model_path = os.path.normpath(cfg.get("model_path") or "")
        checkpoint = os.path.basename(model_path)
        run_dir = os.path.basename(os.path.dirname(model_path))
        if model is None:
            model = " + ".join(x for x in (params.get("pt_model"), checkpoint) if x)
        model_run = "/".join(x for x in (run_dir, checkpoint) if x) or model_run
        job_name = params.get("output_file") or os.path.basename(
            os.path.normpath(outdir or "")) or job_name
        seq_type = params.get("seq_type", 2)

    missing = [n for n, v in (("output directory", outdir),
                              ("query FASTA", query_file),
                              ("target FASTA", target_file)) if not v]
    if missing:
        print("build_report: no %s given (pass config.json or the matching option)"
              % ", ".join(missing), file=sys.stderr)
        return 2

    bundle = build_bundle(outdir, query_file, target_file,
                          threshold if threshold is not None else 0.5,
                          model or "unspecified", model_run, job_name, seq_type)

    raw = json.dumps(bundle, separators=(",", ":"))
    if args.bundle_out:
        with open(args.bundle_out, "w", encoding="utf-8") as fh:
            fh.write(raw)

    # The report renders one pair at a time and has nothing to render without
    # one, so a job where everything was held back gets the short page instead.
    html = (render(raw, template_path) if bundle["pairs"]
            else render_nothing_scored(bundle))

    dest = args.outfile
    if not dest:
        base = os.path.basename(newest(outdir, "_class_labels.txt") or "")
        prefix = base[:-len("_class_labels.txt")] if base else ""
        dest = os.path.join(outdir, (prefix + "_" if prefix else "")
                            + "interface_report.html")
    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(html)
    if not args.quiet:
        print("build_report: wrote %s  (%s bytes, %d pair(s))"
              % (dest, format(len(html.encode("utf-8")), ","),
                 len(bundle["pairs"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
