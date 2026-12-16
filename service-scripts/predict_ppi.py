#!/usr/bin/env python
# Carla M. Mann
# 2025-06-23

import transformers
import datasets
import pandas as pd
import numpy as np
import torch
import sys
import json
import os
import Bio.SeqIO
import Bio.Seq
import Bio.SeqRecord
import ast
import datetime
import os
import warnings

# Suppress warnings when divide by zero while calculating metrics
#warnings.filterwarnings("ignore", category = RuntimeWarning)
# Suppress deprecation warnings
#warnings.filterwarnings("ignore", category = DeprecationWarning)
# Suppress the seqeval "0"/"1" are not recognized as labels error
#warnings.filterwarnings("ignore", category = UserWarning)
# Suppress warnings about modifying dataframes
pd.set_option("mode.chained_assignment", None)
# Suppress warnings about future deprecations
#warnings.filterwarnings("ignore", category = FutureWarning)

# Disable the progress bar so that it isn't displayed
transformers.utils.logging.disable_progress_bar()

# Handle reading in fasta files
def read_fasta(file):
    reject_list = []
    
    try:
        seqs = list(Bio.SeqIO.parse(file, "fasta"))
        
        # Strip any * from the end of protein sequences
        # And check if they are protein
        for record in seqs:
            clean_seq = str(record.seq).replace("*", "")
            record.seq = Bio.Seq.Seq(clean_seq)
            if not is_protein(record):
                reject_list.append(record.id)
            
    except Exception as e:
        err = str(e)
        sys.stderr.write(err)

    if len(reject_list) > 0:
        print(reject_list)
        sys.stderr.write("Warning: one or more input sequences appear to be DNA:\n")
        for item in reject_list:
            print(item, file=sys.stderr)

    return(seqs)

def is_protein(seq_record: Bio.SeqRecord) -> bool:
    # Define sets
    dna_letters = set("ACGTUN")
    protein_letters = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")
    
    seq_letters = set(str(seq_record.seq).upper())
    
    if seq_letters <= dna_letters:
        # Only DNA letters → not protein
        return False
    elif seq_letters <= protein_letters:
        # Only protein letters (but not pure DNA letters) → protein
        return True
    else:
        # Mixed/ambiguous/invalid → conservative False
        return False
        
def get_seq_combinations(seqs1, seqs2):
    id_list = []
    s1_list = []
    s2_list = []
    l1_list = []
    l2_list = []
    n1_list = []
    n2_list = []

    #
    # The pair id carries the position of the pair in the query x target
    # product, and that prefix is what makes it unique.
    #
    # Without it the id is <name1>_<name2>, and two different pairs can produce
    # the same string, because "_" is both the separator and a legal character
    # in a name: a query "a" against a target "b_c" joins to "a_b_c", and so
    # does "a_b" against "c". Two records repeating a name in one file collide
    # the same way. Anything keyed by the id -- the attention sidecar -- then
    # silently holds one pair's data under another pair's name.
    #
    # The prefix is unique whatever the names are, because each pair occupies
    # one position. It does not make the id splittable back into two names --
    # that is not recoverable once joined, since BV-BRC feature ids contain
    # underscores themselves -- so anything needing the names separately is
    # still handed them separately, as the skipped-pairs file is.
    #
    pair_index = 0

    for record1 in seqs1:
        for record2 in seqs2:
            id_list.append("p%06d_%s_%s" % (pair_index, record1.name, record2.name))
            pair_index += 1
            s1_list.append(str(record1.seq).upper())
            s2_list.append(str(record2.seq).upper())
            l1 = "0" * len(str(record1.seq))
            l2 = "0" * len(str(record2.seq))
            l1_list.append(l1)
            l2_list.append(l2)
            # The two names are kept apart as well as joined. "ids" is
            # <name1>_<name2>, and a BV-BRC feature id contains underscores of
            # its own, so once joined there is no way back to the two halves --
            # anything downstream that needs them separately has to be handed
            # them separately.
            n1_list.append(record1.name)
            n2_list.append(record2.name)

    rdf = pd.DataFrame(zip(id_list, s1_list, s2_list, l1_list, l2_list, n1_list, n2_list), columns = ["ids", "seq1", "seq2", "labels1", "labels2", "name1", "name2"])
    return(rdf)
    
def split_into_tokens(string):
    ret_list = list(string)
    ret_list = [s for s in string if s != " "]
    return(ret_list)

# Splits a string of numerical characters into individual int digits
def split_numeric_string_into_tokens(string):
    ret_list = list(string)
    ret_list = [int(s) for s in string if s!= " "]
    return(ret_list)
    
def preprocess_fn(examples, tokenizer):
    seq1 = [split_into_tokens(seq) for seq in examples["seq1"]]
    seq2 = [split_into_tokens(seq) for seq in examples["seq2"]]
    
    lab1 = [split_numeric_string_into_tokens(labs) for labs in examples["labels1"]]
    lab2 = [split_numeric_string_into_tokens(labs) for labs in examples["labels2"]]

    labels = [l1 + [-100] + l2 for l1, l2 in zip(lab1, lab2)]
    inputs = tokenizer(seq1, seq2, is_split_into_words = True)
    inputs["labels"] = labels
    return(inputs)
    
# The encoder takes 1024 tokens. For a bipartite pair that is both sequences
# plus <cls> and two <eos>, so the longest pair that fits is 1021 residues
# across the two chains.
TOKEN_LIMIT = 1024
# <cls> at the front, <eos> after each chain. ESM uses a single separator, not
# two, which was checked against EsmTokenizer.build_inputs_with_special_tokens
# rather than assumed.
CONTROL_TOKENS = 3


def filter_long_examples(example):
    '''Filter function applied by Huggingface dataset's "filter" function to kick out items from the dataset that are too long (>1024 token>
    '''
    return(len(example["input_ids"]) <= TOKEN_LIMIT)


def split_on_token_limit(tokenized_dset, limit = TOKEN_LIMIT):
    '''Separate the pairs that fit the encoder from the ones that do not.

    This is the check that filter_long_examples was written for and that nothing
    was calling: the live path tokenized every pair and sent all of them to the
    model. Nothing else screens them either -- the preflight in App-CEPI-PPI.pl
    asks for a fixed block of resources without looking at the input -- so an
    over-length pair used to be scored anyway. ESM-2 positions are rotary and
    generated from the actual sequence length, so it does not fail on a position
    lookup; it simply runs past the length the model was trained on, at
    quadratic attention cost, and returns numbers with nothing standing behind
    them.

    Returns (kept, skipped) where kept is the dataset to score and skipped is a
    list of records describing what was held back and why. Both are in the
    dataset's own order.
    '''
    lengths = [len(ids) for ids in tokenized_dset["input_ids"]]

    keep_rows = [i for i, n in enumerate(lengths) if n <= limit]
    skip_rows = [i for i, n in enumerate(lengths) if n > limit]

    skipped = []
    for i in skip_rows:
        row = tokenized_dset[i]
        skipped.append({
            "ids": row["ids"],
            "name1": row.get("name1", ""),
            "name2": row.get("name2", ""),
            "len1": len(row["seq1"]),
            "len2": len(row["seq2"]),
            "tokens": lengths[i],
            "limit": limit,
            # Stated as residues rather than tokens: the submitter chose
            # sequences, not tokens, and the two differ by the control tokens
            # the encoder adds around and between them.
            "reason": "combined length over the %d-residue maximum"
                      % (limit - CONTROL_TOKENS),
        })

    return((tokenized_dset.select(keep_rows), skipped))


def write_skipped_pairs(path, skipped):
    '''Record the pairs that were not scored, for the report to list.

    Written even when nothing was skipped: an empty file with a header says
    "every pair was scored", while a missing file says only that this version of
    the pipeline did not look.
    '''
    cols = ["ids", "name1", "name2", "len1", "len2", "tokens", "limit", "reason"]
    pd.DataFrame(skipped, columns = cols).to_csv(path, sep = "\t", index = False)
    return(path)

#
# ---------------------------------------------------------------- attention
#
# Cross-chain attention, reduced on the way out of the model and written to a
# sidecar beside the other outputs for the report to draw.
#
# The picture the report draws has one column per residue of chain A and one row
# per residue of chain B, so it is a rectangle the shape of the two chains -- 195
# wide by 597 tall for a spike-RBD against an ACE2 domain. One pixel is then one
# residue of A against one residue of B, which is the whole point: it needs no
# arithmetic from whoever is looking at it.
#
# What that costs. There is one picture per head, so the report carries
#
#     len(A) x len(B) x n_layers x n_heads
#
# numbers in all. For 195 x 597 at 120 heads that is 13,969,800 -- measured at
# 109 MB of HTML, 3.5 s to open, 435 MB of browser memory. Workable.
#
# The limit below exists for one case only: the longest pair the encoder accepts
# is 1021 residues across the two chains, and split evenly (510 x 511) that is
# 31 million numbers, around 240 MB. That page is too heavy to hand someone in a
# browser tab. Past the limit, neighbouring residues are merged so that one
# pixel covers several -- the same number from each chain, so a pixel is 2 of A
# against 2 of B rather than 2 against 5, which nobody can read off a tooltip.
# The picture stays a rectangle either way; only how much protein a pixel covers
# changes, and the figure says so in words when it is more than one.
#
# At 16 million and 120 heads the line falls at len(A) * len(B) <= 133,333: a
# 365 x 365 pair, or a 220 x 600 one, still gets one pixel per residue, and so
# does anything smaller. That covers the domain-sized inputs this service is
# realistically asked for. Raise it to stop merging entirely; the cost is a page
# of up to ~240 MB for a maximum-length pair.
#
# The report recomputes ceil(length / bin) to lay out its axes, so it and this
# have to agree on the formula; the sizes travel in the sidecar rather than
# being assumed at either end.
#
ATT_MAX_CELLS_PER_PAIR = 16_000_000

# Rounding the stored weights. They are normalised to [0, 1], drawn into one of
# six shades, and reported in the tooltip to three decimals -- so three is
# exactly what the figure can show, and more is only file size.
ATT_DECIMALS = 3


def attention_bin_size(l1, l2, n_maps, budget = ATT_MAX_CELLS_PER_PAIR):
    '''Residues per cell, the same on both axes.

    Returns 1 -- one cell per residue -- whenever the whole pair fits the
    budget, and otherwise the smallest square block that does.
    '''
    b = 1
    while b < max(l1, l2):
        nba = -(-l1 // b)                       # ceil without importing math
        nbb = -(-l2 // b)
        if nba * nbb * n_maps <= budget:
            break
        b += 1
    return(b)


def reduce_pair_attention(attentions, ex, l1, l2):
    '''Reduce one example's attention to the per-head maps the report reads.

    Parameters
    ----------
    attentions : tuple of torch tensors
        One per layer, each (batch, heads, tokens, tokens), as returned by a
        Huggingface model called with output_attentions = True.
    ex : int
        Index of this example within the batch.
    l1, l2 : int
        Residue counts of chain A and chain B. The token layout written by
        preprocess_fn is <cls> A <eos> B <eos>, so chain A occupies tokens
        1..l1 and chain B occupies tokens l1+2..l1+l2+1.

    Returns
    -------
    dict with n_layers, n_heads, bin_a, bin_b, direction, summary and maps.

    Both directions are averaged. Attention is not symmetric: the weight from an
    A residue to a B residue is a different quantity from the weight back, and
    each is normalised over its own row, so this is the mean of two shares
    rather than of two comparable magnitudes. It is what the report displays and
    it says so; a strongly one-directional head is flattened by it.

    Each head's map is scaled to [0, 1] by its own maximum, because the report
    paints every head through one colour ramp and unnormalised heads would not
    be comparable on it. The summary value kept per head is the mean weight over
    the cross-block *before* that scaling, so it still ranks heads by how much
    cross-chain mass they carry.
    '''
    pad = torch.nn.functional.pad

    a_slice = slice(1, 1 + l1)
    b_slice = slice(1 + l1 + 1, 1 + l1 + 1 + l2)

    n_maps = len(attentions) * attentions[0].shape[1]
    bin_a = bin_b = attention_bin_size(l1, l2, n_maps)
    nba = -(-l1 // bin_a)
    nbb = -(-l2 // bin_b)
    pad_a = nba * bin_a - l1
    pad_b = nbb * bin_b - l2

    summary, scales, maps = [], [], {}

    for layer, att in enumerate(attentions):
        m = att[ex]                                   # (heads, tokens, tokens)
        ab = m[:, a_slice, b_slice]                   # (heads, l1, l2)
        ba = m[:, b_slice, a_slice]                   # (heads, l2, l1)
        mean = (ab + ba.transpose(1, 2)) / 2.0        # (heads, l1, l2)

        # Mean weight per head over the whole cross-block, before normalising.
        summary.append([float(v) for v in mean.mean(dim = (1, 2)).detach().cpu()])

        # Bin by summing each block and dividing by how many real cells it
        # held, so an edge bin that is only part full is still an average and
        # not a value dragged towards zero by its padding.
        x = pad(mean, (0, pad_b, 0, pad_a))
        c = pad(torch.ones_like(mean), (0, pad_b, 0, pad_a))
        heads = mean.shape[0]
        x = x.reshape(heads, nba, bin_a, nbb, bin_b).sum(dim = (2, 4))
        c = c.reshape(heads, nba, bin_a, nbb, bin_b).sum(dim = (2, 4))
        binned = x / c.clamp(min = 1.0)               # (heads, nba, nbb)

        #
        # Each head is scaled to [0, 1] by its own maximum so that one colour
        # ramp can serve every head. That makes the heads incomparable to each
        # other, though, and anything that combines them -- the aggregate views
        # -- would count a head that barely attends across the chains as heavily
        # as one that does nothing else.
        #
        # So the divisor is kept. One float per head, against the millions in
        # the maps, and with it the reader can be put back on the original
        # scale: true weight = stored weight x scale.
        #
        peak = binned.amax(dim = (1, 2), keepdim = True).clamp(min = 1e-12)
        scales.append([round(float(v), 8) for v in peak.flatten().detach().cpu()])
        binned = binned / peak

        # The report indexes its flat array as y * n_bins_a + x with y the chain
        # B bin, so rows have to be chain B: transpose before flattening.
        binned = binned.transpose(1, 2).contiguous()  # (heads, nbb, nba)

        # Round in float64, not float32. Rounding a float32 leaves the nearest
        # float32 to the rounded value, and .tolist() then widens that to a
        # double whose shortest round-tripping text is the full expansion --
        # 0.871999979019165 where 0.872 was meant. Every weight then costs about
        # 20 bytes of JSON instead of 7, which is most of the file.
        binned = torch.round(binned.double() * 10 ** ATT_DECIMALS) / 10 ** ATT_DECIMALS
        flat = binned.reshape(heads, -1).detach().cpu().tolist()
        for h in range(heads):
            maps["L%dH%d" % (layer, h)] = flat[h]

    # The report shades the selector grid by indexing a six-colour ramp with
    # value * 6, so the summary has to land in [0, 1]. Scale by the largest head
    # in this pair: only the ranking is used.
    top = max((v for row in summary for v in row), default = 0.0)
    if top > 0:
        summary = [[round(v / top, ATT_DECIMALS) for v in row] for row in summary]

    return({
        "n_layers": len(attentions),
        "n_heads": len(summary[0]) if summary else 0,
        "bin_a": bin_a,
        "bin_b": bin_b,
        #
        # The grid the flat maps unpack into. A reader can work these out from
        # the chain lengths and the bin sizes, and should check that it agrees
        # -- but it cannot catch a map stored the wrong way round from the
        # length alone, because nba * nbb and nbb * nba are the same number.
        # Recording the shape is what makes a transposed or mis-binned map a
        # detectable error rather than a quietly meaningless figure.
        #
        "n_bins_a": nba,
        "n_bins_b": nbb,
        "direction": "mean",
        "summary": summary,
        "scales": scales,
        "maps": maps,
    })
    
def process_output(outputs, batch, tokenizer):
    '''Proccesses output from the model for predicting interfacial residues from two protein sequences.
    Reports the logits, so that performance can be examined using different thresholds after the fact.

    Parameters
    ----------
    outputs : torch tensor 
        The output tensor from a Huggingface model
    batch : 
        The output batch from a Huggingface model
    tokenizer: Huggingface tokenizer

    Returns
    -------
    ret_frame : pandas dataframe
        A dataframe with ten columns for protein sequence 1, protein sequence 2, the predicted 
        labels for protein 1, the predicted labels for protein 2, the actual ground truth labels 
        for protein 1, ground truth labels for protein 2, and the number of true positive, true 
        negative, false positive, and false negative predictions: ["Prot1", "Prot2", "Labels1", 
        "Labels2", "Actual1", "Actual2", "TP", "TN", "FP", "FN"]
    '''
    tp, tn, fp, fn = [], [], [], []

    # Get the predictions and compare to the batch labels
    logits = outputs.logits
    pos_probs = torch.sigmoid(logits[:, :, 1]) # Convert logits to probabilities
    pred_labels = (pos_probs * 10**3).round() / (10**3) # Round the logit to 3 decimal points for space
    
    # Move the result tensor to CPU.
    #
    # .tolist() rather than list(np.array(...)): under NumPy 2 the latter calls
    # Tensor.__array__(dtype=None, copy=False), which torch does not accept, so
    # every batch emitted a DeprecationWarning. It also yields np.int64 scalars,
    # and these values are appended straight into the returned frame (act1/act2
    # below are not .tolist()'d the way lab1/lab2 are) -- so they reached the
    # output as numpy scalars. .tolist() drops numpy from the path entirely and
    # gives plain ints; slicing and the -100 comparison behave identically.
    #
    batch_labels = [batch["labels"][i].detach().cpu().tolist() for i in range(len(batch["input_ids"]))]

    # Get the original input sequence from the tokenized sequence in the bath
    decoded = [tokenizer.decode(b) for b in batch["input_ids"]]
    prot1 = [d.split("<eos>")[0].replace("<cls>", "").replace(" ", "") for d in decoded]
    prot2 = [d.split("<eos>")[1].replace(" ", "") for d in decoded]

    # Replace unknown tokens with "X" amino acid
    prot1 = [p.replace("<unk>", "X") for p in prot1]
    prot2 = [p.replace("<unk>", "X") for p in prot2]

    
    pdf = pd.DataFrame(zip(pred_labels, batch_labels, prot1, prot2))
    pdf.columns = ["preds", "actual", "prot1", "prot2"]

    prot1_l, prot2_l = [], []
    lab1_l,  lab2_l  = [], []
    act1_l,  act2_l  = [], []

    for i in range(len(pdf)):
        # Make a temporary dataframe to hold the contents of the other dataframe
        tdf = pd.DataFrame(zip(pdf.preds[i], pdf.actual[i]), columns = ["preds", "actual"])

        # Get the actual and predicted labels
        preds = pdf.preds[i]
        actual = pdf.actual[i]

        # Get the label indices that are part of each sequence
        l1 = len(pdf.prot1[i])
        l2 = len(pdf.prot2[i])
        
        # Split the ground truth and predicted labels to correspond to the original sequences
        lab1 = preds[1 : 1 + l1]
        lab2 = preds[1 + l1 + 1 : 1 + l1 + 1 + l2]
        act1 = actual[1 : 1 + l1]
        act2 = actual[1 + l1 + 1 : 1 + l1 + 1 + l2]

        # Find the places that are a -100 (indicating separator/end of sequence),
        # and kick them out
        tdf_n100 = tdf[tdf.actual != -100]
        
        tp.append(len(tdf_n100[(tdf_n100.preds == 1) & (tdf_n100.actual == 1)]))
        tn.append(len(tdf_n100[(tdf_n100.preds == 0) & (tdf_n100.actual == 0)]))
        fp.append(len(tdf_n100[(tdf_n100.preds == 1) & (tdf_n100.actual == 0)]))
        fn.append(len(tdf_n100[(tdf_n100.preds == 0) & (tdf_n100.actual == 1)]))

        prot1_l.append(pdf.prot1[i])
        prot2_l.append(pdf.prot2[i])
        lab1_l.append(lab1.tolist())
        lab2_l.append(lab2.tolist())
        act1_l.append(act1)
        act2_l.append(act2)

    # Make dataframe
    ret_frame = pd.DataFrame(zip(prot1_l, prot2_l, lab1_l, lab2_l, act1_l, act2_l, tp, tn, fp, fn), 
                             columns = [  "Prot1",  "Prot2", 
                                        "Labels1", "Labels2", 
                                        "Actual1", "Actual2", 
                                        "TP", "TN", "FP", "FN"])
    return(ret_frame)

def process_output_s3(outputs, batch, tokenizer):
    '''Proccesses output from the model for predicting interfacial residues from two protein sequences.
    Reports the logits, so that performance can be examined using different thresholds after the fact.

    Parameters
    ----------
    outputs : torch tensor 
        The output tensor from a Huggingface model
    batch : 
        The output batch from a Huggingface model
    tokenizer : Huggingface tokenizer

    Returns
    -------
    ret_frame : pandas dataframe
        A dataframe with thirteen columns for protein sequence 1, protein sequence 2, protein sequnce 3, 
        predicted labels for protein 1, predicted labels for protein 2, predicted labels for protein 3, 
        actual ground truth labels for protein 1, ground truth labels for protein 2, ground truth labels 
        for protein 3, and the number of true positive, true negative, false positive, and false negative 
        predictions: ["Prot1", "Prot2", "Prot3", "Labels1", "Labels2", "Labels3", "Actual1", "Actual2", 
        "Actual3", "TP", "TN", "FP", "FN"]
    '''
    tp, tn, fp, fn = [], [], [], []

    # Get the predictions and compare to the batch labels
    logits       = outputs.logits
    pos_probs    = torch.sigmoid(logits[:, :, 1]) # Convert logits to probabilities
    pred_labels  = (pos_probs * 10**3).round() / (10**3)
    batch_labels = [batch["labels"][i].detach().cpu().tolist() for i in range(len(batch["input_ids"]))]

    # Get the input sequences
    decoded = [tokenizer.decode(b) for b in batch["input_ids"]]
    prot1 = [d.split("<eos>")[0].replace("<cls>", "").replace(" ", "") for d in decoded]
    prot2 = [d.split("<eos>")[1].replace(" ", "") for d in decoded]
    prot3 = [d.split("<eos>")[2].replace(" ", "") for d in decoded]

    prot1 = [p.replace("<unk>", "X") for p in prot1]
    prot2 = [p.replace("<unk>", "X") for p in prot2]
    prot3 = [p.replace("<unk>", "X") for p in prot3]

    # Find the places that are a -100, and kick them out of the preds and the batch labels
    pdf = pd.DataFrame(zip(pred_labels, batch_labels, prot1, prot2, prot3))
    pdf.columns = ["preds", "actual", "prot1", "prot2", "prot3"]

    prot1_l, prot2_l, prot3_l = [], [], []
    lab1_l,   lab2_l,  lab3_l = [], [], []
    act1_l,   act2_l,  act3_l = [], [], []

    for i in range(len(pdf)):
        # Make a temporary dataframe to hold the contents of the other dataframe
        tdf = pd.DataFrame(zip(pdf.preds[i], pdf.actual[i]), columns = ["preds", "actual"])

        # Get the predicted labels
        preds = pdf.preds[i]
        actual = pdf.actual[i]

        # Get the label indices that are part of each sequence
        l1 = len(pdf.prot1[i])
        l2 = len(pdf.prot2[i])
        l3 = len(pdf.prot3[i])

        # Split the ground truth and predicted labels to correspond to the original sequences
        # The additional 1s account for separator tokens
        lab1 = preds[1 : 1 + l1]
        lab2 = preds[1 + l1 + 1 : 1 + l1 + 1 + l2]
        lab3 = preds[1 + l1 + 1 + l2 + 1 : 1 + l1 + 1 + l2 + 1 + l3]
        act1 = actual[1 : 1 + l1]
        act2 = actual[1 + l1 + 1 : 1 + l1 + 1 + l2]
        act3 = actual[1 + l1 + 1 + l2 + 1 : 1 + l1 + 1 + l2 + 1 + l3]
        # Find the places that are a -100 (indicating separator/end of sequence),
        # and kick them out
        tdf_n100 = tdf[tdf.actual != -100]
        tp.append(len(tdf_n100[(tdf_n100.preds == 1) & (tdf_n100.actual == 1)]))
        tn.append(len(tdf_n100[(tdf_n100.preds == 0) & (tdf_n100.actual == 0)]))
        fp.append(len(tdf_n100[(tdf_n100.preds == 1) & (tdf_n100.actual == 0)]))
        fn.append(len(tdf_n100[(tdf_n100.preds == 0) & (tdf_n100.actual == 1)]))

        prot1_l.append(pdf.prot1[i])
        prot2_l.append(pdf.prot2[i])
        prot3_l.append(pdf.prot3[i])
        lab1_l.append(lab1.tolist())
        lab2_l.append(lab2.tolist())
        lab3_l.append(lab3.tolist())
        act1_l.append(act1)
        act2_l.append(act2)
        act3_l.append(act3)

    # Make dataframe
    ret_frame = pd.DataFrame(zip(prot1_l, prot2_l, prot3_l, lab1_l, lab2_l, lab3_l, 
                                 act1_l, act2_l, act3_l, tp, tn, fp, fn), 
                                 columns = [  "Prot1",   "Prot2",   "Prot3", 
                                            "Labels1", "Labels2", "Labels3", 
                                            "Actual1", "Actual2", "Actual3", 
                                            "TP", "TN", "FP", "FN"])
    return(ret_frame)

class Predictions:
    '''Just the logits, carried away from the model's own output object.

    get_test_results holds one of these per batch until every batch has run.
    Holding the model's output object instead would hold its attention tensors
    with it -- several gigabytes for a batch of eight 1024-token pairs, times
    the number of batches -- and there is no way to drop them from it after the
    fact. Huggingface's ModelOutput skips its mapping entry when a field is set
    to None, so `outputs.attentions = None` leaves the attribute reading None
    while the tensors stay reachable through the mapping, and __delitem__
    raises outright. Copying out the one field that is wanted is the only
    reliable way to let the rest go.
    '''

    __slots__ = ("logits",)

    def __init__(self, logits):
        self.logits = logits


def write_attention_sidecar(path, ids, records):
    '''Write the reduced attention for every scored pair.

    One JSON object, keyed by the same pair id the other outputs carry. The
    per-pair entries hold their own bin sizes, because those are chosen from
    the chains' lengths and so differ from pair to pair; the top level repeats
    the first pair's values as a default for a reader that wants one.
    '''
    pairs = {}
    for pair_id, rec in zip(ids, records):
        if not rec:
            continue
        #
        # get_seq_combinations prefixes every id with the pair's position, so no
        # two pairs can arrive here under the same key and this cannot fire. It
        # stays as a tripwire: if the id scheme is ever changed back to
        # <name1>_<name2>, a collision would otherwise file one pair's attention
        # under another pair's name and the report would draw it against the
        # wrong sequences.
        #
        if pair_id in pairs:
            sys.stderr.write("predict_ppi: two pairs share the id %s -- pair ids are "
                             "supposed to be unique; attention is recorded for the "
                             "first only\n" % pair_id)
            continue
        pairs[pair_id] = rec

    if not pairs:
        return(None)

    first = next(iter(pairs.values()))
    doc = {
        "n_layers": first["n_layers"],
        "n_heads": first["n_heads"],
        "bin_a": first["bin_a"],
        "bin_b": first["bin_b"],
        "direction": first["direction"],
        "pairs": pairs,
    }
    with open(path, "w") as fh:
        json.dump(doc, fh, separators = (",", ":"))
    return(path)


def get_test_results(dataset, model, data_collator, collect_attention = False,
                     eos_id = None):
    '''Sets up and then runs the dataset through the model.

    Parameters
    ----------
    dataset : Huggingface datasetdict
        Dataset containing the examples to run through the model
    model : Huggingface model
        Fine-tuned model for running the predictions
    data_collator : Huggingface datacollator
    collect_attention : bool
        Ask the model for attention weights and reduce them per example. Costs
        time and GPU memory, so it is off unless the caller wants the sidecar.
    eos_id : int
        End-of-sequence token id, used to find the chain boundaries. Required
        when collect_attention is set.

    Returns
    -------
    (output_list, batch_list, attention_list) : tuple

    output_list : list
        A list of the outputs (predictions) from the model on the dataset
    batch_list : list
        A list of the batched inputs to the model
    attention_list : list
        One reduced attention record per example, in dataset order, or an empty
        list when collect_attention is not set. An example whose tokens are not
        the two-chain layout contributes None.

    '''
    dataloader_params = {
        "batch_size": 8, # Use 8 because higher tends to cause Out of Memory issues
        "collate_fn": data_collator,
        "num_workers": 4,
        "pin_memory": True,
    }

    # Get the data loaded and move to GPU
    dataloader = torch.utils.data.DataLoader(dataset, **dataloader_params)
    # The service always runs this on a GPU node -- App-CEPI-PPI.pl asks for one
    # in its preflight -- and that is the only configuration it is tuned for.
    # Falling back to the CPU rather than raising lets the same code be run by
    # hand on a workstation for a single pair, which is how the output format
    # gets checked without booking a GPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    
    output_list, batch_list, attention_list = [], [], []
    attention_warned = False

    # Get the predictions
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            outputs = model(**batch, output_attentions = collect_attention)

            if collect_attention and not getattr(outputs, "attentions", None):
                # Asked for and not delivered. Worth saying out loud rather than
                # quietly writing no sidecar: it means the model came back on an
                # attention path that does not materialise the weights, and the
                # report will show its attention section as unavailable.
                if not attention_warned:
                    sys.stderr.write("predict_ppi: attention was requested but the "
                                     "model returned none; the report will have no "
                                     "attention section\n")
                    attention_warned = True

            if collect_attention and getattr(outputs, "attentions", None):
                for ex in range(len(batch["input_ids"])):
                    l1, l2 = chain_lengths(batch["input_ids"][ex], eos_id)
                    if l1 and l2:
                        attention_list.append(
                            reduce_pair_attention(outputs.attentions, ex, l1, l2))
                    else:
                        # Not the two-chain layout this reduction assumes.
                        attention_list.append(None)

            # Only the logits are kept. See Predictions: the attention tensors
            # for a batch are gigabytes, output_list lives until every batch has
            # run, and they cannot be detached from the model's output object
            # afterwards -- so the logits are copied out and the output object,
            # attentions and all, is left to be collected with this iteration.
            output_list.append(Predictions(outputs.logits))
            batch_list.append(batch)
            del outputs
    return((output_list, batch_list, attention_list))


def chain_lengths(input_ids, eos_id):
    '''Residue counts of the two chains in one tokenized pair.

    preprocess_fn builds <cls> A <eos> B <eos>, and the collator pads after
    that, so the first two end-of-sequence tokens are the separators and
    everything beyond the second one is padding.

    Returns (0, 0) for anything that is not that layout -- a tripartite example,
    or a truncated one -- so the caller can skip it rather than slice garbage.
    '''
    ids = input_ids.detach().cpu().tolist()
    stops = [i for i, t in enumerate(ids) if t == eos_id]
    if len(stops) < 2:
        return((0, 0))
    first, second = stops[0], stops[1]
    l1 = first - 1
    l2 = second - first - 1
    if l1 <= 0 or l2 <= 0:
        return((0, 0))
    return((l1, l2))

def evaluate_test_results(output_batch, tokenizer):
    '''Takes the output of the model for two protein sequences and formats it nicely 
    for human (and machine-readable) output.
    
    Parameters
    ----------
    output_batch : tuple
        A tuple of the output and batch returned by the Huggingface model
    tokenizer : Huggingface tokenizer

    Returns
    -------
    pandas dataframe
        A pandas dataframe, where each row consists of processed output for each input set of sequences.
    '''
    outputs = output_batch[0]
    batch = output_batch[1]
    r_frames = []
    for i in range(len(outputs)):
        r_frames.append(process_output(outputs[i], batch[i], tokenizer))
    return(pd.concat(r_frames))
    
def evaluate_test_results_s3(output_batch, tokenizer):
    '''Takes the output of the model for three protein sequences and formats it nicely 
    for human (and machine-readable) output.
    
    Parameters
    ----------
    output_batch : tuple
        A tuple of the output and batch returned by the Huggingface model
    tokenizer : Huggingface tokenizer

    Returns
    -------
    pandas dataframe
        A pandas dataframe, where each row consists of processed output for each input set of sequences.
    ''' 
    outputs = output_batch[0]
    batch = output_batch[1]
    r_frames = []
    for i in range(len(outputs)):
        r_frames.append(process_output_s3(outputs[i], batch[i], tokenizer))

    return(pd.concat(r_frames))
    
def get_inference_results(dset, model, data_collator, tokenizer,
                          collect_attention = False):
    '''Function to call the downstream functions for running the model in inference on
    a dataset (two interacting proteins), and then evaluating the results.

    Parameters
    ----------
    dset : Huggingface dataset object
    model : Huggingface TokenClassification model
        Fine-tuned Huggingface model
    data_collator : Huggingface data_collator object
        The data_collator for the dataset
    tokenizer : Huggingface tokenizer
        Tokenizer for tokenizing the input sequences

    Returns
    -------
    evalres : pandas dataframe
        A dataframe with columns reporting the sequences of the input proteins, the probability the model assigns to each amino acid of bel>
    attention : list
        One reduced attention record per pair, in the same order as the rows of
        evalres, or an empty list when collect_attention is not set.
    '''
    res = get_test_results(dset, model, data_collator,
                           collect_attention = collect_attention,
                           eos_id = tokenizer.eos_token_id)
    evalres = evaluate_test_results(res, tokenizer)
    return(evalres, res[2])

def get_inference_results_s3(dset, model, data_collator, tokenizer):
    '''Function to call the downstream functions for running the model in inference on
    a dataset (three interacting proteins - heavy/light chain of antibody + antigen), 
    and then evaluating the results.

    Parameters
    ----------
    dset : Huggingface dataset object
    model : Huggingface TokenClassification model
        Fine-tuned Huggingface model
    data_collator : Huggingface data_collator object
        The data_collator for the dataset
    tokenizer : Huggingface tokenizer
        Tokenizer for tokenizing the input sequences

    Returns
    -------
    evalres : pandas dataframe
        A dataframe with columns reporting the sequences of the input proteins, the probability the model assigns to each amino acid of bel>
    '''
    # No attention here: the reduction is written for a two-chain cross-block
    # and a tripartite example has three chains.
    res = get_test_results(dset, model, data_collator)
    evalres = evaluate_test_results_s3(res, tokenizer)
    return(evalres)

def convert_labels_to_class(lab_list, t):
    label_list = []
    for item in lab_list:
        if item < t:
            label_list.append(0)
        else:
            label_list.append(1)

    return(label_list)

def assign_output_labels(mdf, threshold):
    mdf["Classes1"] = mdf["Labels1"].apply(lambda x: convert_labels_to_class(x, threshold))
    mdf["Classes2"] = mdf["Labels2"].apply(lambda x: convert_labels_to_class(x, threshold))
    return(mdf)
    
def produce_class_output(rdf_file, idf_file, threshold):
    rdf = pd.read_csv(rdf_file, delimiter = "\t")
    ids = pd.read_csv(idf_file, delimiter = "\t")

    #
    # Joined on the pair id, which get_seq_combinations makes unique.
    #
    # This used to join on the two sequence strings, which failed two ways.
    #
    # Two pairs carrying the same sequences -- a record repeated in one of the
    # input files, or the same pair submitted twice -- each matched both of the
    # other's rows, and the join multiplied them.
    #
    # And the sequences in the results file are not the submitted ones: they are
    # rebuilt from the tokens by process_output, which turns any residue outside
    # the model's vocabulary into "X". A pair containing one matched nothing and
    # dropped out of this file silently, taking its predictions with it.
    #
    # Joining on the id also means the sequences written here are the ones the
    # user submitted rather than the token round-trip.
    #
    mdf = ids.merge(rdf[["ids", "Labels1", "Labels2"]], how = "inner", on = "ids")

    missing = len(ids) - len(mdf)
    if missing:
        sys.stderr.write("predict_ppi: %d scored pair(s) have no row in the "
                         "results file\n" % missing)

    list_columns = ["Labels1", "Labels2"]

    for col in list_columns:
        mdf[col] = mdf[col].apply(ast.literal_eval)

    adf = assign_output_labels(mdf, threshold)

    return(adf)

def main(config):
    with open(config, "r") as f:
        config = json.load(f)
    
    output_dir = config["output_data_dir"]
    query_file = config["query"]
    target_file = config["target"]
    seq_type = config["params"]["seq_type"]
    model_path = config["model_path"]
    t_seed = config["params"]["t_seed"]
    pt_model = config["params"]["pt_model"]
    t = config["params"]["threshold"]

    #
    # Cross-chain attention: OFF.
    #
    # The extraction works and is tested, but the maps are not yet worth putting
    # in front of anyone. On the one complex checked against a structure, the
    # best heads reached about 2.5x the base rate for contacts and the combined
    # views did worse than the best single head -- interesting enough to keep
    # working on, not good enough to ship. Leaving it on would also add a
    # sizeable file to every job for a figure the report no longer draws.
    #
    # Nothing below has been removed. Set save_attention in config.json to turn
    # it back on for a single run, or flip this default once the figures earn
    # their place. The report has its own switch, ATTENTION_ENABLED.
    #
    save_attention = config["params"].get("save_attention", False)

    now = datetime.datetime.now()
    ts = now.strftime("%Y_%m%d_%H%M")

    ###### Run in inference #######
    transformers.set_seed(t_seed)

    # Create the tokenizer and collator from ESM2
    # tokenizer = transformers.AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D", do_lower_case = False, is_split_into_tokens = Tru>
    tokenizer = transformers.AutoTokenizer.from_pretrained(pt_model, do_lower_case = False, is_split_into_tokens = True)
    data_collator = transformers.DataCollatorForTokenClassification(tokenizer = tokenizer)

    # Load and tokenize the dataset, filtering out examples > 1024 tokens long
    #tokenized_dset = datasets.Dataset.load_from_disk(config["datafile"])
    #tokenized_dset = tokenized_dset.filter(filter_long_examples)

    # Load fasta files
    seqs1 = read_fasta(query_file)
    seqs2 = read_fasta(target_file)

    # Create the pairings
    sdf = get_seq_combinations(seqs1, seqs2)

    dset = datasets.Dataset.from_pandas(sdf)

    tokenized_dset = dset.map(preprocess_fn, batched = True, fn_kwargs={"tokenizer": tokenizer})

    # Hold back the pairs the encoder cannot take, and keep a record of them.
    # Everything downstream works from scored_dset, so the ids file and the
    # attention sidecar line up with the rows that were actually scored.
    scored_dset, skipped_pairs = split_on_token_limit(tokenized_dset)
    if skipped_pairs:
        sys.stderr.write("%d of %d pair(s) exceed the %d-token limit and will not "
                         "be scored\n" % (len(skipped_pairs), len(tokenized_dset),
                                          TOKEN_LIMIT))
        for s in skipped_pairs:
            sys.stderr.write("  %s: %d + %d aa, %d tokens\n"
                             % (s["ids"], s["len1"], s["len2"], s["tokens"]))

    # Setup the model, using the default config from ESM2, but loading a fine-tuned model
    # mconfig = transformers.models.esm.configuration_esm.EsmConfig.from_pretrained("facebook/esm2_t6_8M_UR50D")
    mconfig = transformers.models.esm.configuration_esm.EsmConfig.from_pretrained(pt_model)

    #
    # Returning attention weights needs the eager attention path: the fused
    # kernels never materialise the matrix, so a model left on its default
    # implementation either warns and silently falls back or hands back None.
    # Asking for it up front is what makes output_attentions reliable. The
    # argument is ignored by transformers old enough not to know it, hence the
    # retry rather than a version check.
    #
    mkwargs = {"config": mconfig}
    if save_attention:
        mkwargs["attn_implementation"] = "eager"
    try:
        model = transformers.EsmForTokenClassification.from_pretrained(model_path, **mkwargs)
    except TypeError:
        mkwargs.pop("attn_implementation", None)
        model = transformers.EsmForTokenClassification.from_pretrained(model_path, **mkwargs)

    model.eval()

    # Ouptut file names
    ifn = os.path.join(output_dir, ts + "_inference_results.tsv")
    ids_fn = os.path.join(output_dir, ts + "_sequence_ids.txt")
    lfn = os.path.join(output_dir, ts + "_class_labels.txt")
    afn = os.path.join(output_dir, ts + "_attention.json")
    sfn = os.path.join(output_dir, ts + "_skipped_pairs.tsv")

    # Always written, so the report can tell "nothing was skipped" apart from
    # "nobody checked".
    write_skipped_pairs(sfn, skipped_pairs)

    #
    # Every pair held back leaves nothing to score. Write the empty outputs with
    # their headers and stop: the skipped file above is the result in that case,
    # and the report reads it and says so. Going on would reach pd.concat([]),
    # which raises, and the job would look like a crash rather than a job whose
    # input did not fit.
    #
    if len(scored_dset) == 0:
        sys.stderr.write("No pair is short enough to score; writing empty results\n")
        empty = pd.DataFrame(columns = ["ids", "Name1", "Name2", "Prot1", "Prot2",
                                        "Labels1", "Labels2", "Actual1", "Actual2",
                                        "TP", "TN", "FP", "FN"])
        empty.to_csv(ifn, index = None, sep = "\t")
        pd.DataFrame(columns = ["ids", "Name1", "Name2", "Prot1", "Prot2"]).to_csv(ids_fn, sep = "\t", index = False)
        pd.DataFrame(columns = ["ids", "Name1", "Name2", "Prot1", "Prot2",
                                "Labels1", "Labels2",
                                "Classes1", "Classes2"]).to_csv(lfn, sep = "\t", index = False)
        return(0)

    # Differentiate between pseudo-tripartite - antibody heavy and light chain vs antigen (3) - and bi-partite (protein vs protein)
    #
    # seq_type lives under config["params"] (App-PPI.pl nests the whole params
    # hash there); there is no top-level copy, so reading config["seq_type"]
    # here raised KeyError on every job. Use the local read at the top of main().
    #
    # str() because the JSON type is caller-dependent and nothing coerces it:
    # AppScript::preprocess_parameters only special-cases bool and enum, so an
    # int-typed param arrives as whatever the submitter sent. Observed '2' (a
    # string) from a real job, while the app spec's own default is the number 2
    # -- and a bare 3 != "3" is True in Python, which would have taken the
    # bipartite branch silently instead of crashing.
    attention_records = []
    if str(seq_type) != "3":
        inference_results, attention_records = get_inference_results(   scored_dset.select_columns(["input_ids", "attention_mask", "labels"]), model, data_collator, tokenizer, collect_attention = save_attention)
    else:
        inference_results = get_inference_results_s3(scored_dset.select_columns(["input_ids", "attention_mask", "labels"]), model, data_collator, tokenizer)

    #
    # Attach the pair id and the two input names, by position: the dataloader
    # does not shuffle, so row i of the results is row i of scored_dset.
    #
    # They are written into the file because a reader has to be able to get from
    # a row back to the FASTA records it came from. The id alone cannot do that
    # -- it is <position>_<name1>_<name2> and the two names cannot be split out
    # of it, since a BV-BRC feature id contains underscores itself -- and
    # matching on the sequence text cannot either, because the sequences here
    # are rebuilt from the tokens and two records may share a sequence anyway.
    #
    inference_results = inference_results.reset_index(drop = True)
    inference_results.insert(0, "ids", scored_dset["ids"])
    inference_results.insert(1, "Name1", scored_dset["name1"])
    inference_results.insert(2, "Name2", scored_dset["name2"])

    inference_results.to_csv(ifn, index = None, sep = "\t")

    #
    # The attention sidecar, keyed by the same pair id the other outputs carry.
    # The dataloader does not shuffle, so the nth record belongs to the nth row
    # of scored_dset; that is the only thing tying a record to its pair, which
    # is why it reads the scored subset and not the full set of pairings.
    #
    # Written separately from the TSVs because the per-residue columns there are
    # already stringified lists and a per-head matrix in the same table would
    # make the file unreadable to anything but this pipeline.
    #
    if attention_records:
        write_attention_sidecar(afn, scored_dset["ids"], attention_records)

    # Convert to pandas DataFrame
    df = scored_dset.to_pandas()

    # Select columns. Name1/Name2 are the FASTA ids of the two records this pair
    # was built from; Prot1/Prot2 are their sequences, as submitted.
    df_subset = df[["ids", "name1", "name2", "seq1", "seq2"]]
    df_subset.columns = ["ids", "Name1", "Name2", "Prot1", "Prot2"]

    # Write to tab-separated file
    df_subset.to_csv(ids_fn, sep='\t', index = False)

    lab_out = produce_class_output(ifn, ids_fn, t)

    lab_out.to_csv(lfn, sep = "\t", index = False)

    return(0)

if __name__ == "__main__":

    #print("hello world")
    main(sys.argv[1])
