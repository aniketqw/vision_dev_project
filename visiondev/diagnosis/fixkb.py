"""
diagnosis/fixkb.py
==================
Fault -> fix knowledge base (the retrieval half of the report's RAG).

Each card in knowledge/fix_cards.jsonl maps a diagnosed failure bucket (blur, noise, jpeg, pixelate, none)
to a concrete change: symptom, cause, fix, code, expected effect, evidence level and source.

retrieve(tag, query_text, k) returns the k best cards for a bucket: the card must list the tag,
then cards are ranked by evidence level and by word overlap between the card text and the
query (the VLM root cause plus the confusion pairs of that bucket).
"""
import json
import re
from pathlib import Path
from typing import Dict, List

KB_PATH = Path(__file__).resolve().parents[1] / "knowledge" / "fix_cards.jsonl"
_EVIDENCE_WEIGHT = {"literature": 1.0, "standard": 0.6, "hypothesis": 0.2}
_STOP = {"the", "a", "an", "of", "and", "to", "in", "is", "are", "for", "on", "with", "that", "this",
         "it", "as", "by", "be", "or", "at", "from", "not", "no", "so", "can", "model", "image", "images"}


def load_cards(path: Path = KB_PATH) -> List[Dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOP}


def retrieve(tag: str, query_text: str = "", k: int = 2, cards: List[Dict] = None,
             signals: set = frozenset()) -> List[Dict]:
    cards = cards if cards is not None else load_cards()
    q = _tokens(query_text)
    scored = []
    for c in cards:
        if tag not in c["distortions"]:
            continue
        ctext = " ".join([c["symptom"], c["cause"], c["fix"]])
        overlap = len(q & _tokens(ctext)) / (len(q) or 1)
        # a card written for this tag is a closer match than a generic multi-tag card, even a better-evidenced one
        specificity = 1.0 / len(c["distortions"])
        boost = 1.5 if c.get("when") and set(c["when"]) & set(signals) else 0.0
        scored.append((boost + 0.5 * _EVIDENCE_WEIGHT[c["evidence_level"]] + overlap + 1.0 * specificity, c))
    scored.sort(key=lambda t: -t[0])
    return [c for _, c in scored[:k]]


def training_signals(training: Dict) -> set:
    """
    What the training curve says about the model, used to rank cards.
      undertrained : accuracy was still rising at the last epoch (>= 1 point) or the run is under 5 epochs
      overfitting  : validation loss is well above train loss and accuracy stopped rising
      low_accuracy : best accuracy under 80%
    """
    eps = training.get("epochs", [])
    acc = [e["accuracy"] for e in eps]
    sig = set()
    if len(acc) >= 2 and acc[-1] - acc[-2] >= 0.01 or len(acc) < 5:
        sig.add("undertrained")
    tl, vl = training.get("final_train_loss") or 0, training.get("final_val_loss") or 0
    if tl and vl > 1.3 * tl and len(acc) >= 2 and acc[-1] - acc[-2] < 0.01:
        sig.add("overfitting")
    if (training.get("best_accuracy") or 0) < 0.80:
        sig.add("low_accuracy")
    return sig


def format_candidates(per_tag: Dict[str, List[Dict]]) -> str:
    """Prompt block listing the retrieved cards, so the recommendation step can choose among them."""
    lines = []
    for tag, cards in per_tag.items():
        for c in cards:
            lines.append(f"  [{c['id']}] ({tag}, evidence: {c['evidence_level']}) {c['fix']} "
                         f"Expected: {c['expected_effect']}")
    return "\n".join(lines) or "  (none)"


# Visual signals read from the VLM's own conclusion (post-hoc option, off by default): a small lexicon of photographic terms.
# A term counts only if it is not negated in the few words before it ("no tint", "normal exposure", "not dark").
_VISUAL_LEXICON = {
    "dark_images": ["underexpos", "too dark", "very dark", "overall dark", "images are dark", "image is dark", "dark image", "low light",
                    "low-light", "dim ", "poorly lit", "low brightness", "brightness is low", "lack of brightness", "low exposure"],
    "colour_cast": ["colour cast", "color cast", "tint", "bluish", "yellowish", "reddish", "greenish", "orange cast", "colour shift", "color shift",
                    "unnatural colo"],
    "overlay": ["patch", "overlay", "watermark", "marker", "coloured square", "colored square", "colored box", "coloured box", "sticker",
                "text on the image", "border"],
}
_NEGATORS = ("no ", "not ", "without ", "natural", "normal", "absence", "free of", "lack of any", "neither", "isn't", "aren't", "doesn't", "does not")


def visual_signals(text: str) -> set:
    """Signals ('dark_images', 'colour_cast', 'overlay') that the VLM's conclusion states positively. Used only when asked for."""
    t = (text or "").lower()
    found = set()
    for sig, terms in _VISUAL_LEXICON.items():
        for term in terms:
            for m in re.finditer(re.escape(term), t):
                before = t[max(0, m.start() - 40):m.start()]
                if not any(n in before for n in _NEGATORS):
                    found.add(sig)
                    break
    return found
