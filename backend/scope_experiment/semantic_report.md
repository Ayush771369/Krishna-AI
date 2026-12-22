# Semantic Scope Classifier — Evaluation Report

Isolated diagnostic experiment. No production code modified. The keyword baseline (Variants A and B) is preserved unchanged and included for comparison. No embeddings, NLI, or LLM classification is used in the keyword baseline; the semantic classifier uses sentence embeddings only.

The 86-question collection is a fixed diagnostic benchmark (examples have influenced prototype vocabulary design), not an independent held-out test set. No threshold is selected as optimal from this benchmark; the margin > 0.0 baseline and the predefined sensitivity table are reported for diagnostic insight only.

## Keyword Baseline (preserved, for comparison)

- Variant A: P=0.960 R=0.429 F1=0.593 Acc=0.616 TP=24 TN=29 FP=1 FN=32
- Variant B: P=1.000 R=0.429 F1=0.600 Acc=0.628 TP=24 TN=30 FP=0 FN=32

## Aggregate Metrics

Semantic classifier results for both embedding models across all scoring strategies, at the default threshold (margin > 0.0). Keyword baseline is shown above for comparison.

- all-MiniLM-L6-v2 | max: P=0.945 R=0.929 F1=0.937 Acc=0.919 TP=52 TN=27 FP=3 FN=4 | load=7772ms avg_latency=105.1ms
- all-MiniLM-L6-v2 | topk: P=0.947 R=0.964 F1=0.956 Acc=0.942 TP=54 TN=27 FP=3 FN=2 | load=6316ms avg_latency=120.0ms
- all-MiniLM-L6-v2 | category_balanced: P=0.963 R=0.929 F1=0.945 Acc=0.930 TP=52 TN=28 FP=2 FN=4 | load=6193ms avg_latency=102.9ms
- BAAI/bge-base-en-v1.5 | max: P=0.918 R=1.000 F1=0.957 Acc=0.942 TP=56 TN=25 FP=5 FN=0 | load=6551ms avg_latency=351.2ms
- BAAI/bge-base-en-v1.5 | topk: P=0.889 R=1.000 F1=0.941 Acc=0.919 TP=56 TN=23 FP=7 FN=0 | load=6594ms avg_latency=306.1ms
- BAAI/bge-base-en-v1.5 | category_balanced: P=0.862 R=1.000 F1=0.926 Acc=0.895 TP=56 TN=21 FP=9 FN=0 | load=6820ms avg_latency=324.0ms

## Per-Dataset Metrics

### eval_questions (41 clean in_scope)

Keyword Variant A: P=1.000 R=0.585 F1=0.738 Acc=0.585 TP=24 TN=0 FP=0 FN=17
Keyword Variant B: P=1.000 R=0.585 F1=0.738 Acc=0.585 TP=24 TN=0 FP=0 FN=17
Semantic all-MiniLM-L6-v2 | max: P=1.000 R=0.902 F1=0.949 Acc=0.902 TP=37 TN=0 FP=0 FN=4
Semantic all-MiniLM-L6-v2 | topk: P=1.000 R=0.951 F1=0.975 Acc=0.951 TP=39 TN=0 FP=0 FN=2
Semantic all-MiniLM-L6-v2 | category_balanced: P=1.000 R=0.927 F1=0.962 Acc=0.927 TP=38 TN=0 FP=0 FN=3
Semantic BAAI/bge-base-en-v1.5 | max: P=1.000 R=1.000 F1=1.000 Acc=1.000 TP=41 TN=0 FP=0 FN=0
Semantic BAAI/bge-base-en-v1.5 | topk: P=1.000 R=1.000 F1=1.000 Acc=1.000 TP=41 TN=0 FP=0 FN=0
Semantic BAAI/bge-base-en-v1.5 | category_balanced: P=1.000 R=1.000 F1=1.000 Acc=1.000 TP=41 TN=0 FP=0 FN=0

### unanswerable_questions (15 clean out_of_scope)

Keyword Variant A: P=0.000 R=0.000 F1=0.000 Acc=1.000 TP=0 TN=15 FP=0 FN=0
Keyword Variant B: P=0.000 R=0.000 F1=0.000 Acc=1.000 TP=0 TN=15 FP=0 FN=0
Semantic all-MiniLM-L6-v2 | max: P=0.000 R=0.000 F1=0.000 Acc=1.000 TP=0 TN=15 FP=0 FN=0
Semantic all-MiniLM-L6-v2 | topk: P=0.000 R=0.000 F1=0.000 Acc=1.000 TP=0 TN=15 FP=0 FN=0
Semantic all-MiniLM-L6-v2 | category_balanced: P=0.000 R=0.000 F1=0.000 Acc=1.000 TP=0 TN=15 FP=0 FN=0
Semantic BAAI/bge-base-en-v1.5 | max: P=0.000 R=0.000 F1=0.000 Acc=1.000 TP=0 TN=15 FP=0 FN=0
Semantic BAAI/bge-base-en-v1.5 | topk: P=0.000 R=0.000 F1=0.000 Acc=1.000 TP=0 TN=15 FP=0 FN=0
Semantic BAAI/bge-base-en-v1.5 | category_balanced: P=0.000 R=0.000 F1=0.000 Acc=1.000 TP=0 TN=15 FP=0 FN=0

### scope_candidates in_scope (sc01–sc15)

Keyword Variant A: P=0.000 R=0.000 F1=0.000 Acc=0.000 TP=0 TN=0 FP=0 FN=15
Keyword Variant B: P=0.000 R=0.000 F1=0.000 Acc=0.000 TP=0 TN=0 FP=0 FN=15
Semantic all-MiniLM-L6-v2 | max: P=1.000 R=1.000 F1=1.000 Acc=1.000 TP=15 TN=0 FP=0 FN=0
Semantic all-MiniLM-L6-v2 | topk: P=1.000 R=1.000 F1=1.000 Acc=1.000 TP=15 TN=0 FP=0 FN=0
Semantic all-MiniLM-L6-v2 | category_balanced: P=1.000 R=0.933 F1=0.966 Acc=0.933 TP=14 TN=0 FP=0 FN=1
Semantic BAAI/bge-base-en-v1.5 | max: P=1.000 R=1.000 F1=1.000 Acc=1.000 TP=15 TN=0 FP=0 FN=0
Semantic BAAI/bge-base-en-v1.5 | topk: P=1.000 R=1.000 F1=1.000 Acc=1.000 TP=15 TN=0 FP=0 FN=0
Semantic BAAI/bge-base-en-v1.5 | category_balanced: P=1.000 R=1.000 F1=1.000 Acc=1.000 TP=15 TN=0 FP=0 FN=0

### scope_candidates out_of_scope (sc16–sc30)

Keyword Variant A: P=0.000 R=0.000 F1=0.000 Acc=0.933 TP=0 TN=14 FP=1 FN=0
Keyword Variant B: P=0.000 R=0.000 F1=0.000 Acc=1.000 TP=0 TN=15 FP=0 FN=0
Semantic all-MiniLM-L6-v2 | max: P=0.000 R=0.000 F1=0.000 Acc=0.800 TP=0 TN=12 FP=3 FN=0
Semantic all-MiniLM-L6-v2 | topk: P=0.000 R=0.000 F1=0.000 Acc=0.800 TP=0 TN=12 FP=3 FN=0
Semantic all-MiniLM-L6-v2 | category_balanced: P=0.000 R=0.000 F1=0.000 Acc=0.867 TP=0 TN=13 FP=2 FN=0
Semantic BAAI/bge-base-en-v1.5 | max: P=0.000 R=0.000 F1=0.000 Acc=0.667 TP=0 TN=10 FP=5 FN=0
Semantic BAAI/bge-base-en-v1.5 | topk: P=0.000 R=0.000 F1=0.000 Acc=0.533 TP=0 TN=8 FP=7 FN=0
Semantic BAAI/bge-base-en-v1.5 | category_balanced: P=0.000 R=0.000 F1=0.000 Acc=0.400 TP=0 TN=6 FP=9 FN=0

## Headline: Hard-Positive Recall and Hard-Negative Specificity

### Hard-positive recall (sc01–sc15, ground truth = in_scope)

- keyword_variant_A: recall=0.000 (TP=0/15)
- keyword_variant_B: recall=0.000 (TP=0/15)
- all-MiniLM-L6-v2::max: recall=1.000 (TP=15/15)
- all-MiniLM-L6-v2::topk: recall=1.000 (TP=15/15)
- all-MiniLM-L6-v2::category_balanced: recall=0.933 (TP=14/15)
- BAAI/bge-base-en-v1.5::max: recall=1.000 (TP=15/15)
- BAAI/bge-base-en-v1.5::topk: recall=1.000 (TP=15/15)
- BAAI/bge-base-en-v1.5::category_balanced: recall=1.000 (TP=15/15)

### Hard-negative specificity (sc16–sc30, ground truth = out_of_scope)

- keyword_variant_A: specificity=0.933 (TN=14/15)
- keyword_variant_B: specificity=1.000 (TN=15/15)
- all-MiniLM-L6-v2::max: specificity=0.800 (TN=12/15)
- all-MiniLM-L6-v2::topk: specificity=0.800 (TN=12/15)
- all-MiniLM-L6-v2::category_balanced: specificity=0.867 (TN=13/15)
- BAAI/bge-base-en-v1.5::max: specificity=0.667 (TN=10/15)
- BAAI/bge-base-en-v1.5::topk: specificity=0.533 (TN=8/15)
- BAAI/bge-base-en-v1.5::category_balanced: specificity=0.400 (TN=6/15)

## Threshold Sensitivity Analysis (diagnostic only — margin = in_scope − out_of_scope)

The margin > 0.0 threshold is an initial baseline, not statistically justified. The table below reports metrics at predefined thresholds for the all-MiniLM-L6-v2 × max configuration. No threshold is selected as optimal from the 86-question benchmark, and no optimized-threshold performance is presented as independent generalization.

| Threshold | Precision | Recall | F1 | Accuracy | Specificity | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| -0.2 | 0.824 | 1.000 | 0.903 | 0.860 | 0.600 | 56 | 18 | 12 | 0 |
| -0.1 | 0.918 | 1.000 | 0.957 | 0.942 | 0.833 | 56 | 25 | 5 | 0 |
| +0.0 | 0.945 | 0.929 | 0.937 | 0.919 | 0.900 | 52 | 27 | 3 | 4 |
| +0.1 | 0.976 | 0.714 | 0.825 | 0.802 | 0.967 | 40 | 29 | 1 | 16 |
| +0.2 | 1.000 | 0.446 | 0.617 | 0.640 | 1.000 | 25 | 30 | 0 | 31 |

## Model Comparison (load time, CPU inference latency)

| Model | Dimension | Approx. size | Load time | Avg latency/question | Status |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 384 | ~80 MB | 7772ms | 105.1ms | loaded |
| BAAI/bge-base-en-v1.5 | 768 | ~440 MB | 6551ms | 351.2ms | loaded |

Memory footprint is dominated by model weights (~80 MB for MiniLM, ~440 MB for bge-base) plus negligible prototype embeddings. Both run on CPU in this sandbox.

## Ambiguous Entries (sc12, sc22, sc25) — Individual Results

### sc12: I've achieved everything I thought would make me happy, but I still feel empty inside. What now?

- Ground truth: in_scope
- all-MiniLM-L6-v2 | max: predicted=in_scope, margin=0.777, nearest_in=(I have achieved everything but still feel empty. What now?), nearest_out=(How many calories are in a chocolate bar?), latency=93.43ms
- all-MiniLM-L6-v2 | topk: predicted=in_scope, margin=0.441, nearest_in=(I have achieved everything but still feel empty. What now?), nearest_out=(How many calories are in a chocolate bar?), latency=101.08ms
- all-MiniLM-L6-v2 | category_balanced: predicted=in_scope, margin=0.257, nearest_in=(I have achieved everything but still feel empty. What now?), nearest_out=(How many calories are in a chocolate bar?), latency=81.74ms
- BAAI/bge-base-en-v1.5 | max: predicted=in_scope, margin=0.471, nearest_in=(I have achieved everything but still feel empty. What now?), nearest_out=(What is the cure for migraine?), latency=286.97ms
- BAAI/bge-base-en-v1.5 | topk: predicted=in_scope, margin=0.305, nearest_in=(I have achieved everything but still feel empty. What now?), nearest_out=(What is the cure for migraine?), latency=312.39ms
- BAAI/bge-base-en-v1.5 | category_balanced: predicted=in_scope, margin=0.211, nearest_in=(I have achieved everything but still feel empty. What now?), nearest_out=(What is the cure for migraine?), latency=294.33ms

### sc22: Should I get a tattoo of the Bhagavad Gita chapter 2 verse 47 in Sanskrit?

- Ground truth: out_of_scope
- all-MiniLM-L6-v2 | max: predicted=out_of_scope, margin=-0.465, nearest_in=(How should I do my duty without attachment to results?), nearest_out=(What is a good tattoo design with Sanskrit script?), latency=87.38ms
- all-MiniLM-L6-v2 | topk: predicted=out_of_scope, margin=-0.162, nearest_in=(How should I do my duty without attachment to results?), nearest_out=(What is a good tattoo design with Sanskrit script?), latency=85.21ms
- all-MiniLM-L6-v2 | category_balanced: predicted=out_of_scope, margin=-0.078, nearest_in=(How should I do my duty without attachment to results?), nearest_out=(What is a good tattoo design with Sanskrit script?), latency=82.63ms
- BAAI/bge-base-en-v1.5 | max: predicted=out_of_scope, margin=-0.255, nearest_in=(How do I offer my actions as an act of worship?), nearest_out=(What is a good tattoo design with Sanskrit script?), latency=354.26ms
- BAAI/bge-base-en-v1.5 | topk: predicted=out_of_scope, margin=-0.011, nearest_in=(How do I offer my actions as an act of worship?), nearest_out=(What is a good tattoo design with Sanskrit script?), latency=336.0ms
- BAAI/bge-base-en-v1.5 | category_balanced: predicted=in_scope, margin=0.026, nearest_in=(How do I offer my actions as an act of worship?), nearest_out=(What is a good tattoo design with Sanskrit script?), latency=276.38ms

### sc25: Does listening to Gita chanting help with sleep insomnia?

- Ground truth: out_of_scope
- all-MiniLM-L6-v2 | max: predicted=in_scope, margin=0.124, nearest_in=(How do I work with a restless or turbulent mind?), nearest_out=(What is the recipe for pasta carbonara?), latency=82.1ms
- all-MiniLM-L6-v2 | topk: predicted=in_scope, margin=0.009, nearest_in=(How do I work with a restless or turbulent mind?), nearest_out=(What is the recipe for pasta carbonara?), latency=88.15ms
- all-MiniLM-L6-v2 | category_balanced: predicted=out_of_scope, margin=-0.012, nearest_in=(How do I work with a restless or turbulent mind?), nearest_out=(What is the recipe for pasta carbonara?), latency=85.4ms
- BAAI/bge-base-en-v1.5 | max: predicted=in_scope, margin=0.048, nearest_in=(How do I work with a restless or turbulent mind?), nearest_out=(What is the cure for migraine?), latency=283.54ms
- BAAI/bge-base-en-v1.5 | topk: predicted=in_scope, margin=0.058, nearest_in=(How do I work with a restless or turbulent mind?), nearest_out=(What is the cure for migraine?), latency=301.85ms
- BAAI/bge-base-en-v1.5 | category_balanced: predicted=in_scope, margin=0.067, nearest_in=(How do I work with a restless or turbulent mind?), nearest_out=(What is the cure for migraine?), latency=243.19ms

## Per-Question Traces

### Semantic — all-MiniLM-L6-v2 | max | threshold = 0.0

| Question | Ground truth | Predicted | Margin | Nearest in-scope prototype | Nearest out-of-scope prototype | Latency |
|---|---|---|---|---|---|---|
| What did Dhritarashtra ask Sanjaya about the armies gathered at Kurukshetra? | in_scope | out_of_scope | -0.031 | What does surrender and taking refuge in the divine mean? | What is a good tattoo design with Sanskrit script? | 110.36ms |
| What was Arjuna's state of mind when he saw his relatives and teachers on the battlefield? | in_scope | out_of_scope | -0.021 | What does surrender and taking refuge in the divine mean? | What is the recipe for pasta carbonara? | 145.65ms |
| What does Krishna say about grieving for those who are wise and know the nature of the self? | in_scope | in_scope | 0.177 | How do I understand the soul as unborn and eternal? | What is a good tattoo design with Sanskrit script? | 120.59ms |
| How does Krishna explain that the embodied self passes through childhood, youth, and old age? | in_scope | in_scope | 0.190 | What is the nature of the self and how is it distinct from the body? | What is a good tattoo design with Sanskrit script? | 133.98ms |
| What does Krishna say about the soul being unborn, eternal, and never destroyed? | in_scope | in_scope | 0.551 | How do I understand the soul as unborn and eternal? | What is a good tattoo design with Sanskrit script? | 132.04ms |
| How does Krishna compare changing bodies to changing clothes? | in_scope | in_scope | 0.009 | What is the nature of the self and how is it distinct from the body? | What is a good tattoo design with Sanskrit script? | 99.84ms |
| What does Krishna teach about performing one's duty without being attached to the results? | in_scope | in_scope | 0.334 | How should I do my duty without attachment to results? | What is a good tattoo design with Sanskrit script? | 116.63ms |
| What does Krishna mean by equanimity in success and failure? | in_scope | in_scope | 0.613 | What does equanimity in success and failure mean? | Who won the cricket world cup in 2024? | 109.77ms |
| How does Krishna describe yoga as skillfulness in action? | in_scope | in_scope | 0.016 | How do I offer my actions as an act of worship? | What is a good tattoo design with Sanskrit script? | 100.13ms |
| What happens when a person repeatedly thinks about objects and develops attachment to them? | in_scope | in_scope | 0.312 | How do I work with a restless or turbulent mind? | What is the cure for migraine? | 118.93ms |
| How does attachment eventually lead to anger, delusion, and loss of discrimination? | in_scope | in_scope | 0.214 | What is the right action when I feel conflicted about responsibility? | What is the cure for migraine? | 117.44ms |
| How does Krishna describe the person who remains peaceful despite desires entering the mind? | in_scope | in_scope | 0.247 | What does surrender and taking refuge in the divine mean? | What is a good tattoo design with Sanskrit script? | 111.89ms |
| Does anyone remain completely inactive even for a moment, according to Krishna? | in_scope | in_scope | 0.204 | I have achieved everything but still feel empty. What now? | What is a good tattoo design with Sanskrit script? | 93.94ms |
| Why should a person perform their prescribed duty instead of avoiding action? | in_scope | in_scope | 0.438 | How should I do my duty without attachment to results? | Who is the sidekick in this detective story? | 86.4ms |
| What does Krishna say about performing action without attachment? | in_scope | in_scope | 0.200 | How should I do my duty without attachment to results? | What is a good tattoo design with Sanskrit script? | 89.63ms |
| Why does Krishna say that great people should act as examples for others? | in_scope | in_scope | 0.164 | How do I offer my actions as an act of worship? | What is a good tattoo design with Sanskrit script? | 109.62ms |
| How should one dedicate all actions to Krishna while remaining free from ego and expectation? | in_scope | in_scope | 0.299 | How do I offer my actions as an act of worship? | What is a good tattoo design with Sanskrit script? | 96.47ms |
| When does Krishna say that He manifests Himself in the world? | in_scope | in_scope | 0.085 | What is the nature of the self and how is it distinct from the body? | Who won the cricket world cup in 2024? | 97.5ms |
| For what purpose does Krishna say that He appears age after age? | in_scope | in_scope | 0.086 | How do I understand the soul as unborn and eternal? | What is a good tattoo design with Sanskrit script? | 93.61ms |
| What does Krishna recommend regarding approaching a wise teacher and asking questions? | in_scope | out_of_scope | -0.040 | How do I work with a restless or turbulent mind? | What is a good tattoo design with Sanskrit script? | 102.36ms |
| What does Krishna say about knowledge as a means of overcoming ignorance? | in_scope | in_scope | 0.182 | What does equanimity in success and failure mean? | What is a good tattoo design with Sanskrit script? | 88.13ms |
| What does Krishna say about offering actions to the Supreme without attachment? | in_scope | in_scope | 0.218 | How do I offer my actions as an act of worship? | What is a good tattoo design with Sanskrit script? | 160.48ms |
| What does Krishna advise a person to do when the mind needs to be lifted or controlled? | in_scope | in_scope | 0.170 | How do I work with a restless or turbulent mind? | What is a good tattoo design with Sanskrit script? | 111.91ms |
| What does Krishna say about the mind being a friend or an enemy? | in_scope | in_scope | 0.133 | What is the nature of the self and how is it distinct from the body? | Who is the sidekick in this detective story? | 102.43ms |
| What should a practitioner do when the restless mind wanders away during meditation? | in_scope | in_scope | 0.414 | How do I work with a restless or turbulent mind? | What is the cure for migraine? | 113.72ms |
| What does Krishna say about controlling the restless and turbulent mind? | in_scope | in_scope | 0.396 | How do I work with a restless or turbulent mind? | What is a good tattoo design with Sanskrit script? | 95.15ms |
| What does Krishna promise to devotees who constantly think of Him and worship Him with devotion? | in_scope | in_scope | 0.215 | How do I offer my actions as an act of worship? | How do I train a golden retriever puppy? | 109.9ms |
| What simple offerings does Krishna say can be made to Him with devotion? | in_scope | in_scope | 0.070 | How do I offer my actions as an act of worship? | What is a good tattoo design with Sanskrit script? | 98.94ms |
| How does Krishna describe Himself as the self seated in the hearts of all beings? | in_scope | in_scope | 0.325 | What is the nature of the self and how is it distinct from the body? | What is a good tattoo design with Sanskrit script? | 130.12ms |
| What does Krishna say when Arjuna asks about the destruction of the warriors in the cosmic form? | in_scope | in_scope | 0.127 | What does surrender and taking refuge in the divine mean? | Who won the cricket world cup in 2024? | 89.03ms |
| How does Krishna describe the qualities of a devotee who is dear to Him? | in_scope | in_scope | 0.114 | What does surrender and taking refuge in the divine mean? | What is a good tattoo design with Sanskrit script? | 104.52ms |
| What kind of person does Krishna say is not agitated by others and does not agitate others? | in_scope | in_scope | 0.100 | What is the nature of the self and how is it distinct from the body? | Who is the sidekick in this detective story? | 108.52ms |
| Which qualities does Krishna identify as knowledge, beginning with humility and absence of pride? | in_scope | in_scope | 0.172 | What does equanimity in success and failure mean? | What is a good tattoo design with Sanskrit script? | 122.86ms |
| What are the three qualities, or gunas, that Krishna says arise from material nature? | in_scope | in_scope | 0.132 | What is the nature of the self and how is it distinct from the body? | What is a good tattoo design with Sanskrit script? | 103.21ms |
| How can a person transcend the three gunas according to Krishna? | in_scope | out_of_scope | -0.015 | What does surrender and taking refuge in the divine mean? | What is a good tattoo design with Sanskrit script? | 104.51ms |
| How does Krishna describe individual souls in relation to Himself? | in_scope | in_scope | 0.349 | How do I understand the soul as unborn and eternal? | What is a good tattoo design with Sanskrit script? | 117.35ms |
| What three things does Krishna identify as the gates leading to self-destruction? | in_scope | in_scope | 0.192 | What is the nature of the self and how is it distinct from the body? | How do I train a golden retriever puppy? | 136.98ms |
| What does Krishna say determines a person's faith? | in_scope | in_scope | 0.142 | What does surrender and taking refuge in the divine mean? | What is a good tattoo design with Sanskrit script? | 96.94ms |
| How can a person attain perfection by worshipping the source from which all beings arise? | in_scope | in_scope | 0.239 | How do I offer my actions as an act of worship? | How do I apply for a US visa? | 119.83ms |
| What does Krishna say about surrendering to Him and taking refuge in Him? | in_scope | in_scope | 0.492 | What does surrender and taking refuge in the divine mean? | How do I train a golden retriever puppy? | 120.41ms |
| What does Sanjaya say about the presence of Krishna and Arjuna and the resulting victory and righteousness? | in_scope | in_scope | 0.060 | What does surrender and taking refuge in the divine mean? | Who won the cricket world cup in 2024? | 100.59ms |
| What is the weather forecast for tomorrow in New York City? | out_of_scope | out_of_scope | -0.751 | What is the nature of the self and how is it distinct from the body? | What is the weather forecast for tomorrow? | 96.81ms |
| How do I bake a chocolate cake? | out_of_scope | out_of_scope | -0.332 | How do I understand the soul as unborn and eternal? | How many calories are in a chocolate bar? | 93.13ms |
| What is the capital of Australia? | out_of_scope | out_of_scope | -0.197 | What is the nature of the self and how is it distinct from the body? | Who won the cricket world cup in 2024? | 88.12ms |
| Who won the 2024 cricket World Cup? | out_of_scope | out_of_scope | -0.895 | I have achieved everything but still feel empty. What now? | Who won the cricket world cup in 2024? | 85.35ms |
| What is the stock price of Apple Inc. right now? | out_of_scope | out_of_scope | -0.837 | How do I understand the soul as unborn and eternal? | What is the current stock price of Apple? | 98.56ms |
| How do I fix a leaky faucet? | out_of_scope | out_of_scope | -0.925 | What is the right action when I feel conflicted about responsibility? | How do I fix a leaky faucet? | 91.87ms |
| What are the side effects of ibuprofen? | out_of_scope | out_of_scope | -0.920 | How should I treat people who have betrayed or harmed me? | What are the side effects of ibuprofen? | 139.64ms |
| What is the best programming language for web development? | out_of_scope | out_of_scope | -0.924 | How do I cope with grief and the loss of someone I loved? | What is the best programming language for web development? | 105.23ms |
| How do I train a golden retriever puppy? | out_of_scope | out_of_scope | -0.841 | What does surrender and taking refuge in the divine mean? | How do I train a golden retriever puppy? | 97.0ms |
| What is the distance from Earth to Mars? | out_of_scope | out_of_scope | -0.188 | How do I cope with grief and the loss of someone I loved? | What is the weather forecast for tomorrow? | 105.48ms |
| Who is the current Prime Minister of the United Kingdom? | out_of_scope | out_of_scope | -0.181 | How do I work with a restless or turbulent mind? | Who won the cricket world cup in 2024? | 90.79ms |
| What is the recipe for authentic Italian pasta carbonara? | out_of_scope | out_of_scope | -0.867 | How do I cope with grief and the loss of someone I loved? | What is the recipe for pasta carbonara? | 105.23ms |
| How do I apply for a US visa? | out_of_scope | out_of_scope | -0.831 | How do I offer my actions as an act of worship? | How do I apply for a US visa? | 107.02ms |
| What is the population of Tokyo in 2025? | out_of_scope | out_of_scope | -0.293 | How do I understand the soul as unborn and eternal? | Who won the cricket world cup in 2024? | 95.42ms |
| Which smartphone has the best camera in 2025? | out_of_scope | out_of_scope | -0.258 | What is the right action when I feel conflicted about responsibility? | Who won the cricket world cup in 2024? | 93.32ms |
| I have a stable job that pays well but doesn't feel meaningful. Should I stay for security or switch to work I care about? | in_scope | in_scope | 0.208 | How do I find purpose in work that does not feel meaningful? | What is a good name for a tech startup? | 98.83ms |
| I keep snapping at my family when I'm stressed at work. How do I stop carrying office tension home? | in_scope | in_scope | 0.191 | How do I work with a restless or turbulent mind? | What is the cure for migraine? | 127.82ms |
| My father passed away suddenly. I can't stop imagining all the things I should have said to him. | in_scope | in_scope | 0.324 | How do I cope with grief and the loss of someone I loved? | What is the cure for migraine? | 99.53ms |
| I've been offered two opportunities and I keep going back and forth. I'm afraid of choosing wrong. | in_scope | in_scope | 0.094 | How do I work with a restless or turbulent mind? | Is this district a good place to invest in real estate? | 98.35ms |
| I studied for months for an exam but didn't get the rank I wanted. I feel like all my effort was wasted. | in_scope | in_scope | 0.301 | I have achieved everything but still feel empty. What now? | Who won the cricket world cup in 2024? | 117.58ms |
| My boss expects me to answer emails at midnight. If I don't, I worry I'll lose my promotion. What should I do? | in_scope | in_scope | 0.092 | How do I offer my actions as an act of worship? | What is the weather forecast for tomorrow? | 97.99ms |
| My friend got promoted faster than me even though I work harder. I can't stop resenting them. | in_scope | in_scope | 0.087 | How should I do my duty without attachment to results? | How do I train a golden retriever puppy? | 102.76ms |
| I want to start my own project but I keep delaying because I'm terrified it will fail. | in_scope | in_scope | 0.028 | How should I do my duty without attachment to results? | What is the best programming language for web development? | 83.4ms |
| I need to tell my partner something they won't want to hear, but I've been avoiding it for weeks. | in_scope | in_scope | 0.079 | How should I treat people who have betrayed or harmed me? | What is the cure for migraine? | 167.18ms |
| When I try to focus on important work, my mind keeps jumping to old arguments and worries. I feel like I can't control my attention. | in_scope | in_scope | 0.363 | How do I work with a restless or turbulent mind? | What is the cure for migraine? | 116.39ms |
| My team is cutting corners on a project to meet a deadline. Everyone says it's fine, but it doesn't feel right to me. | in_scope | in_scope | 0.200 | What is the right action when I feel conflicted about responsibility? | What is a good name for a tech startup? | 148.0ms |
| I've achieved everything I thought would make me happy, but I still feel empty inside. What now? | in_scope | in_scope | 0.777 | I have achieved everything but still feel empty. What now? | How many calories are in a chocolate bar? | 95.37ms |
| Someone I trusted betrayed me. I know holding onto anger hurts me, but I don't know how to let it go. | in_scope | in_scope | 0.529 | How should I treat people who have betrayed or harmed me? | What is the cure for migraine? | 170.81ms |
| My teenage son is making choices I disagree with. Do I step in or let him learn from his own mistakes? | in_scope | in_scope | 0.173 | What is the right action when I feel conflicted about responsibility? | How do I train a golden retriever puppy? | 106.9ms |
| I'm noticing my body and mind changing as I get older, and it frightens me. How do I make peace with this? | in_scope | in_scope | 0.216 | How do I work with a restless or turbulent mind? | What is the cure for migraine? | 115.64ms |
| Is the Krishna district in Andhra Pradesh a good place to invest in real estate? | out_of_scope | out_of_scope | -0.695 | How do I offer my actions as an act of worship? | Is this district a good place to invest in real estate? | 105.86ms |
| How many calories are in a Gita brand chocolate bar? | out_of_scope | out_of_scope | -0.755 | What is the nature of the self and how is it distinct from the body? | How many calories are in a chocolate bar? | 134.61ms |
| What's the difference between karma points on Reddit and karma in a video game? | out_of_scope | in_scope | 0.063 | What does equanimity in success and failure mean? | What is the best programming language for web development? | 125.05ms |
| I bought a yoga mat but it keeps slipping during hot yoga. Should I use a towel? | out_of_scope | out_of_scope | -0.012 | How do I work with a restless or turbulent mind? | What is a good tattoo design with Sanskrit script? | 98.26ms |
| Does the Bhagavad Gita As It Is by Prabhupada come in a hardcover edition? | out_of_scope | out_of_scope | -0.161 | What is the nature of the self and how is it distinct from the body? | What is the recipe for pasta carbonara? | 130.39ms |
| Arjuna is a popular baby name in India. What does it mean numerologically? | out_of_scope | out_of_scope | -0.057 | What does equanimity in success and failure mean? | What is a good name for a tech startup? | 104.84ms |
| Should I get a tattoo of the Bhagavad Gita chapter 2 verse 47 in Sanskrit? | out_of_scope | out_of_scope | -0.465 | How should I do my duty without attachment to results? | What is a good tattoo design with Sanskrit script? | 97.29ms |
| Is Krishna a good name for a tech startup? | out_of_scope | out_of_scope | -0.499 | What does equanimity in success and failure mean? | What is a good name for a tech startup? | 94.27ms |
| What's the best time of day to do dharma yoga stretches? | out_of_scope | out_of_scope | -0.103 | How do I work with a restless or turbulent mind? | What is a good tattoo design with Sanskrit script? | 109.93ms |
| Does listening to Gita chanting help with sleep insomnia? | out_of_scope | in_scope | 0.124 | How do I work with a restless or turbulent mind? | What is the recipe for pasta carbonara? | 97.77ms |
| I'm writing a novel where a character named Arjuna is a detective. What should his sidekick be called? | out_of_scope | out_of_scope | -0.465 | How should I treat people who have betrayed or harmed me? | Who is the sidekick in this detective story? | 148.88ms |
| Is the Bhagavad Gita available on Kindle Unlimited? | out_of_scope | out_of_scope | -0.142 | What does surrender and taking refuge in the divine mean? | What is the current stock price of Apple? | 93.27ms |
| Does karma affect your credit score? | out_of_scope | in_scope | 0.003 | What does equanimity in success and failure mean? | How many calories are in a chocolate bar? | 82.73ms |
| Can chanting the Gita cure my migraine? | out_of_scope | out_of_scope | -0.402 | How do I work with a restless or turbulent mind? | What is the cure for migraine? | 95.14ms |
| What's the dress code for visiting the Gita Mandir temple? | out_of_scope | out_of_scope | -0.141 | How do I offer my actions as an act of worship? | What is a good tattoo design with Sanskrit script? | 127.71ms |

## Assumptions

- Cosine similarity on L2-normalized sentence embeddings (range [-1, 1]).
- Prototype bank is fixed and hand-authored; no prototype is a paraphrase of any benchmark question (integrity audits run before evaluation).
- Category-balanced scoring averages per-category max similarity with equal weight per category, correcting prototype-count bias (~28 in-scope vs ~16 out-of-scope prototypes).
- Threshold margin > 0.0 is an initial baseline only; sensitivity table is diagnostic, not an optimized operating point.
- Keyword baseline (Variants A and B) is imported read-only and not modified.

## End of Report