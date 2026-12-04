"""
diagnosis/tools.py
===========
Agent tool functions callable during the verify node of the agentic loop.

Each tool takes mc_stats (loaded from misclassified JSON) and returns a
plain Python dict. The graph.py verify_node calls these tools based on
the hypothesis formed in hypothesise_node and injects the results back
into the agent state before the next loop iteration.

Public API
----------
query_confusion_count(true_class, pred_class, mc_stats)  → Dict
get_epoch_trend(dist_type, mc_stats)                     → Dict
get_distortion_stats(dist_type, mc_stats)                → Dict
get_top_confusion_for_distortion(dist_type, mc_stats, n) → Dict
TOOL_REGISTRY                                            → Dict[str, callable]
"""

import re
from typing import Dict, List


# ── individual tools ───────────────────────────────────────────────────────────

def query_confusion_count(
    true_class: str,
    pred_class: str,
    mc_stats:   Dict,
) -> Dict:
    """
    Return how many times true_class was predicted as pred_class.
    Also returns rank among all confusion pairs (1 = most common).

    Used by the agent to verify hypotheses like:
      "blur on cats causes dog predictions because silhouette is similar"
      → tool confirms: cat→dog is the #1 confusion pair (237 occurrences)
    """
    pairs = mc_stats.get("top_confusion_pairs", [])
    count = 0
    rank  = None
    for i, pair in enumerate(pairs, 1):
        if pair["true"] == true_class and pair["pred"] == pred_class:
            count = pair["count"]
            rank  = i
            break

    total = mc_stats.get("n_misclassified", 1) or 1
    return {
        "true_class":  true_class,
        "pred_class":  pred_class,
        "count":       count,
        "rank":        rank,
        "pct_of_total": round(count / total * 100, 2),
        "interpretation": (
            f"{true_class}→{pred_class} appears {count} times "
            f"({'rank #' + str(rank) if rank else 'not in top 20'} confusion pair, "
            f"{count/total*100:.1f}% of all failures)."
        ),
    }


def get_epoch_trend(dist_type: str, mc_stats: Dict) -> Dict:
    """
    Return how failures for dist_type are distributed across epochs.
    Shows in which epoch each failing image first failed.
    """
    by_dist = mc_stats.get("by_distortion", {})
    info    = by_dist.get(dist_type, {})
    if not info:
        return {"dist_type": dist_type, "error": "No data for this distortion type."}

    epoch_dist = info.get("epoch_distribution", {})
    total_dt   = info.get("count", 1) or 1
    pcts       = {
        f"epoch_{k}": round(v / total_dt * 100, 1)
        for k, v in epoch_dist.items()
    }

    # The distribution is the epoch in which each image FIRST failed, so epoch 0 is always the largest bin.
    # It says how many failing images the model got right at some later epoch and then lost (late first failures),
    # not whether the model is undertrained.
    if epoch_dist:
        epochs_sorted = sorted(epoch_dist.keys())
        first_epoch_pct = epoch_dist.get(epochs_sorted[0], 0) / total_dt * 100
        late_pct = 100 - first_epoch_pct
        interpretation = (
            f"{first_epoch_pct:.0f}% of {dist_type} images already failed in the first epoch; "
            f"{late_pct:.0f}% failed for the first time later (the model had them right earlier). "
            "This is the epoch of FIRST failure, so it does not show how many failures remain at the end."
        )
    else:
        interpretation = "No epoch distribution data available."

    return {
        "dist_type":        dist_type,
        "epoch_pcts":       pcts,
        "total_failures":   total_dt,
        "interpretation":   interpretation,
    }


def get_distortion_stats(dist_type: str, mc_stats: Dict) -> Dict:
    """
    Return a summary of failure statistics for a distortion type.
    Used by the agent to ground its hypothesis in the actual numbers.
    """
    by_dist   = mc_stats.get("by_distortion", {})
    info      = by_dist.get(dist_type, {})
    total_all = mc_stats.get("n_misclassified", 1) or 1

    if not info:
        return {"dist_type": dist_type, "error": "No data for this distortion type."}

    count   = info.get("count", 0)
    pct     = round(count / total_all * 100, 1)
    avg_conf = info.get("avg_confidence", 0)

    top_true = [f"{lbl}({cnt})" for lbl, cnt in info.get("top_true_labels", [])]
    top_pred = [f"{lbl}({cnt})" for lbl, cnt in info.get("top_pred_labels", [])]

    return {
        "dist_type":          dist_type,
        "count":              count,
        "pct_of_total":       pct,
        "avg_conf":           avg_conf,
        "top_true_classes":   top_true,
        "top_pred_classes":   top_pred,
        "interpretation": (
            f"{dist_type.capitalize()} accounts for {pct}% of all failures "
            f"({count} images). Most commonly misclassified: {', '.join(top_true[:3])}. "
            f"Most common wrong predictions: {', '.join(top_pred[:3])}. "
            + ("The tagger found no distortion in these images." if dist_type == "none"
               else f"Avg distortion classifier confidence: {avg_conf:.4f}.")
        ),
    }


def get_top_confusion_for_distortion(
    dist_type: str,
    mc_stats:  Dict,
    n:         int = 5,
) -> Dict:
    """
    Return the top N confusion pairs within a specific distortion type.
    More specific than the global confusion pairs in mc_stats.
    """
    by_dist = mc_stats.get("by_distortion", {})
    info    = by_dist.get(dist_type, {})
    if not info:
        return {"dist_type": dist_type, "error": "No data."}

    # real (true, predicted) pairs counted inside this bucket
    pairs_str = [f"{t}→{p} ({cnt} cases)" for t, p, cnt in info.get("top_pairs", [])[:n]]

    return {
        "dist_type":     dist_type,
        "top_pairs":     pairs_str,
        "interpretation": (
            f"Top confusion pairs for {dist_type}: " + ", ".join(pairs_str)
        ),
    }


# ── typed verification of the VLM claims ──────────────────────────────────────────

SUPPORTED, CONTRADICTED, INSUFFICIENT = "supported", "contradicted", "insufficient"
_DISTORTION_WORDS = {"blur": r"blur", "noise": r"noise|noisy|grain", "pixelate": r"pixelat|low[- ]res",
                     "jpeg": r"jpeg|compression|block(?:ing)? artifact"}
_UNDERTRAIN = (r"under[- ]?train|under[- ]?fit|not (?:yet )?converge|still (?:improving|learning)|more epochs"
               r"|train(?:ed|ing)? (?:longer|more)")


def _verdict(claim: str, verdict: str, evidence: str) -> Dict:
    return {"claim": claim, "verdict": verdict, "evidence": evidence,
            "interpretation": f"{verdict.upper()}: {claim}. {evidence}"}


def check_claims(text: str, dist_type: str, mc_stats: Dict, epochs: List[Dict] = None) -> List[Dict]:
    """Check the checkable claims in a VLM hypothesis against measured numbers.

    Each verdict is `supported`, `contradicted` or `insufficient` (no measurement can decide it). A hypothesis
    with no checkable claim gets one `insufficient` verdict: absence of a check is never reported as support.
    Checks: (1) the bucket's own distortion named as a cause -> its share of all failures; (2) under-training ->
    the accuracy curve; (3) a named confusion pair -> its rank among the measured pairs.
    """
    text_l, out = (text or "").lower(), []
    n_all = mc_stats.get("n_misclassified") or 0
    pat = _DISTORTION_WORDS.get(dist_type)
    if pat and re.search(pat, text_l):
        info = mc_stats.get("by_distortion", {}).get(dist_type, {})
        share = (info.get("count", 0) / n_all) if n_all else 0.0
        claim = f"{dist_type} is a cause of these failures"
        ev = f"the tagger found {dist_type} in {share:.1%} of all failures ({info.get('count', 0)} of {n_all}); "
        if share >= 0.10:
            out.append(_verdict(claim, SUPPORTED, ev + "a substantial share."))
        elif share < 0.05:
            out.append(_verdict(claim, CONTRADICTED, ev + "too small a share to explain the failures."))
        else:
            out.append(_verdict(claim, INSUFFICIENT, ev + "between 5% and 10%: not decisive."))
    if re.search(_UNDERTRAIN, text_l):
        acc = [e["accuracy"] for e in (epochs or []) if e.get("accuracy") is not None]
        claim = "the model is under-trained"
        if len(acc) < 2:
            out.append(_verdict(claim, INSUFFICIENT, "fewer than 2 epochs of accuracy: no curve to judge."))
        else:
            gain = acc[-1] - acc[-2]
            ev = f"accuracy changed {gain * 100:+.2f} points in the last epoch ({acc[-2]:.1%} -> {acc[-1]:.1%}); "
            if gain >= 0.01:
                out.append(_verdict(claim, SUPPORTED, ev + "still rising."))
            elif gain < 0.003:
                out.append(_verdict(claim, CONTRADICTED, ev + "already flat."))
            else:
                out.append(_verdict(claim, INSUFFICIENT, ev + "between flat and rising."))
    named = lambda c: re.search(r"\b" + re.escape(str(c).lower()) + r"s?\b", text_l)
    for rank, pr in enumerate(mc_stats.get("top_confusion_pairs", []), 1):
        if str(pr["true"]) != str(pr["pred"]) and named(pr["true"]) and named(pr["pred"]):
            out.append(_verdict(f"{pr['true']} is confused with {pr['pred']}", SUPPORTED if rank <= 5 else INSUFFICIENT,
                                f"{pr['count']} images, rank #{rank} of the measured pairs."))
            break
    return out or [_verdict("no checkable claim", INSUFFICIENT,
                            "the hypothesis names no distortion, training-curve or class pair that a number can decide.")]


# ── tool registry ──────────────────────────────────────────────────────────────

TOOL_REGISTRY = {
    "query_confusion_count":           query_confusion_count,
    "get_epoch_trend":                 get_epoch_trend,
    "get_distortion_stats":            get_distortion_stats,
    "get_top_confusion_for_distortion": get_top_confusion_for_distortion,
    "check_claims":                    check_claims,
}
