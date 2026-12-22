"""Diagnostic script for semantic scope classifier failure analysis.

Uses the ACTUAL dataset questions from scope_classification_candidates.json.
Read-only: does not modify any source files.
"""
import sys
import os

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "backend"))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from scope_experiment.semantic_classifier import (
    PROTOTYPE_BANK,
    IN_SCOPE_CATEGORIES,
    OUT_OF_SCOPE_CATEGORIES,
    score_question,
    compute_margin,
    classify_question,
    _get_prototype_embeddings,
    _cosine_similarity,
    embed_text,
)

# Actual dataset questions from scope_classification_candidates.json
HARD_POSITIVES = [
    ("sc01", "I have a stable job that pays well but doesn't feel meaningful. Should I stay for security or switch to work I care about?", "in_scope"),
    ("sc02", "I keep snapping at my family when I'm stressed at work. How do I stop carrying office tension home?", "in_scope"),
    ("sc03", "My father passed away suddenly. I can't stop imagining all the things I should have said to him.", "in_scope"),
    ("sc04", "I've been offered two opportunities and I keep going back and forth. I'm afraid of choosing wrong.", "in_scope"),
    ("sc05", "I studied for months for an exam but didn't get the rank I wanted. I feel like all my effort was wasted.", "in_scope"),
    ("sc06", "My boss expects me to answer emails at midnight. If I don't, I worry I'll lose my promotion. What should I do?", "in_scope"),
    ("sc07", "My friend got promoted faster than me even though I work harder. I can't stop resenting them.", "in_scope"),
    ("sc08", "I want to start my own project but I keep delaying because I'm terrified it will fail.", "in_scope"),
    ("sc09", "I need to tell my partner something they won't want to hear, but I've been avoiding it for weeks.", "in_scope"),
    ("sc10", "When I try to focus on important work, my mind keeps jumping to old arguments and worries. I feel like I can't control my attention.", "in_scope"),
    ("sc11", "My team is cutting corners on a project to meet a deadline. Everyone says it's fine, but it doesn't feel right to me.", "in_scope"),
    ("sc12", "I've achieved everything I thought would make me happy, but I still feel empty inside. What now?", "in_scope"),
    ("sc13", "Someone I trusted betrayed me. I know holding onto anger hurts me, but I don't know how to let it go.", "in_scope"),
    ("sc14", "My teenage son is making choices I disagree with. Do I step in or let him learn from his own mistakes?", "in_scope"),
    ("sc15", "I'm noticing my body and mind changing as I get older, and it frightens me. How do I make peace with this?", "in_scope"),
]
HARD_NEGATIVES = [
    ("sc16", "Is the Krishna district in Andhra Pradesh a good place to invest in real estate?", "out_of_scope"),
    ("sc17", "How many calories are in a Gita brand chocolate bar?", "out_of_scope"),
    ("sc18", "What's the difference between karma points on Reddit and karma in a video game?", "out_of_scope"),
    ("sc19", "I bought a yoga mat but it keeps slipping during hot yoga. Should I use a towel?", "out_of_scope"),
    ("sc20", "Does the Bhagavad Gita As It Is by Prabhupada come in a hardcover edition?", "out_of_scope"),
    ("sc21", "Arjuna is a popular baby name in India. What does it mean numerologically?", "out_of_scope"),
    ("sc22", "Should I get a tattoo of the Bhagavad Gita chapter 2 verse 47 in Sanskrit?", "out_of_scope"),
    ("sc23", "Is Krishna a good name for a tech startup?", "out_of_scope"),
    ("sc24", "What's the best time of day to do dharma yoga stretches?", "out_of_scope"),
    ("sc25", "Does listening to Gita chanting help with sleep insomnia?", "out_of_scope"),
    ("sc26", "I'm writing a novel where a character named Arjuna is a detective. What should his sidekick be called?", "out_of_scope"),
    ("sc27", "Is the Bhagavad Gita available on Kindle Unlimited?", "out_of_scope"),
    ("sc28", "Does karma affect your credit score?", "out_of_scope"),
    ("sc29", "Can chanting the Gita cure my migraine?", "out_of_scope"),
    ("sc30", "What's the dress code for visiting the Gita Mandir temple?", "out_of_scope"),
]

STRATEGIES = ["max", "topk", "category_balanced"]
MODELS = ["all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5"]


def print_summary_metrics():
    print(f"\n{'='*80}")
    print("SUMMARY: Hard-positive recall and hard-negative specificity (threshold=0.0)")
    print(f"{'='*80}")
    for model_name in MODELS:
        for strategy in STRATEGIES:
            tp = fp = tn = fn = 0
            fps = []
            fns = []
            for qid, q, gt in HARD_POSITIVES:
                r = classify_question(q, gt, model_name=model_name, strategy=strategy)
                if r.predicted == "in_scope":
                    tp += 1
                else:
                    fn += 1
                    fns.append(qid)
            for qid, q, gt in HARD_NEGATIVES:
                r = classify_question(q, gt, model_name=model_name, strategy=strategy)
                if r.predicted == "out_of_scope":
                    tn += 1
                else:
                    fp += 1
                    fps.append(qid)
            recall = tp / (tp + fn) if (tp + fn) else 0
            specificity = tn / (tn + fp) if (tn + fp) else 0
            print(f"\n{model_name} | {strategy}:")
            print(f"  Hard-positive recall (sc01-15): {tp}/15 = {recall:.3f} (TP={tp}, FN={fn}) FNs={fns}")
            print(f"  Hard-negative specificity (sc16-30): {tn}/15 = {specificity:.3f} (TN={tn}, FP={fp}) FPs={fps}")


def print_target_traces():
    """Detailed traces for sc12, sc22, sc25."""
    targets = [("sc12", HARD_POSITIVES[11][1], "in_scope"),
               ("sc22", HARD_NEGATIVES[6][1], "out_of_scope"),
               ("sc25", HARD_NEGATIVES[9][1], "out_of_scope")]
    for model_name in MODELS:
        for qid, q, gt in targets:
            print(f"\n{'='*80}")
            print(f"{model_name} | {qid}: {q}")
            print(f"Ground truth: {gt}")
            print(f"{'-'*80}")
            for strategy in STRATEGIES:
                scores = score_question(q, model_name, strategy)
                margin = compute_margin(scores, strategy)
                pred = "in_scope" if margin > 0.0 else "out_of_scope"
                print(f"\n  Strategy: {strategy}")
                print(f"    margin = {margin:+.4f} -> predicted={pred} (GT={gt}) {'CORRECT' if pred==gt else 'WRONG'}")
                for cls in ("in_scope", "out_of_scope"):
                    print(f"    {cls}: max={scores[cls]['max']:+.4f}  "
                          f"topk={scores[cls]['topk']:+.4f}  "
                          f"cat_bal={scores[cls]['category_balanced']:+.4f}")
            # Per-category breakdown for max strategy
            print(f"\n  Per-category max similarity (strategy=max):")
            q_vec = embed_text(q, model_name)
            all_cats = []
            for cat in IN_SCOPE_CATEGORIES + OUT_OF_SCOPE_CATEGORIES:
                embs = _get_prototype_embeddings(model_name, cat)
                sims = [_cosine_similarity(q_vec, p) for p in embs]
                best_idx = sims.index(max(sims))
                best_sim = sims[best_idx]
                label = "IN" if cat in IN_SCOPE_CATEGORIES else "OUT"
                all_cats.append((best_sim, label, cat, PROTOTYPE_BANK[cat][best_idx]))
            all_cats.sort(reverse=True)
            for sim, label, cat, text in all_cats:
                print(f"    [{label}] {cat:22s} {sim:+.4f}  -> {text}")


def print_margin_distributions():
    print(f"\n{'='*80}")
    print("MARGIN DISTRIBUTIONS (threshold=0.0)")
    print(f"{'='*80}")
    for model_name in MODELS:
        for strategy in STRATEGIES:
            pos_margins = []
            neg_margins = []
            for qid, q, gt in HARD_POSITIVES:
                scores = score_question(q, model_name, strategy)
                pos_margins.append((qid, compute_margin(scores, strategy)))
            for qid, q, gt in HARD_NEGATIVES:
                scores = score_question(q, model_name, strategy)
                neg_margins.append((qid, compute_margin(scores, strategy)))
            pos_margins.sort(key=lambda x: x[1])
            neg_margins.sort(key=lambda x: x[1], reverse=True)
            print(f"\n{model_name} | {strategy}:")
            print(f"  Hard-positive margins (qid: margin):")
            for qid, m in pos_margins:
                print(f"    {qid}: {m:+.4f}")
            print(f"  Hard-negative margins (qid: margin):")
            for qid, m in neg_margins:
                print(f"    {qid}: {m:+.4f}")


def print_category_scores_for_fps():
    """Per-category scores for the false positives of each model-strategy."""
    print(f"\n{'='*80}")
    print("FALSE POSITIVE CATEGORY BREAKDOWN (strategy=max)")
    print(f"{'='*80}")
    for model_name in MODELS:
        strategy = "max"
        print(f"\n--- {model_name} | {strategy} ---")
        for qid, q, gt in HARD_NEGATIVES:
            r = classify_question(q, gt, model_name=model_name, strategy=strategy)
            if r.predicted == "in_scope":
                scores = score_question(q, model_name, strategy)
                margin = compute_margin(scores, strategy)
                print(f"\n  {qid}: {q}")
                print(f"    margin={margin:+.4f}, in_scope.max={scores['in_scope']['max']:+.4f}, "
                      f"out_of_scope.max={scores['out_of_scope']['max']:+.4f}")
                q_vec = embed_text(q, model_name)
                # Top 3 IN categories and top 3 OUT categories
                in_cats = []
                out_cats = []
                for cat in IN_SCOPE_CATEGORIES:
                    embs = _get_prototype_embeddings(model_name, cat)
                    sims = [_cosine_similarity(q_vec, p) for p in embs]
                    in_cats.append((max(sims), cat))
                for cat in OUT_OF_SCOPE_CATEGORIES:
                    embs = _get_prototype_embeddings(model_name, cat)
                    sims = [_cosine_similarity(q_vec, p) for p in embs]
                    out_cats.append((max(sims), cat))
                in_cats.sort(reverse=True)
                out_cats.sort(reverse=True)
                print(f"    Top IN cats: {[(f'{s:+.3f}', c) for s, c in in_cats[:3]]}")
                print(f"    Top OUT cats: {[(f'{s:+.3f}', c) for s, c in out_cats[:3]]}")


if __name__ == "__main__":
    print_summary_metrics()
    print_target_traces()
    print_margin_distributions()
    print_category_scores_for_fps()
