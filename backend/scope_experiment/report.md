# Keyword-Classification Baseline — Evaluation Report

Isolated diagnostic experiment. No production code modified. No embeddings, NLI, or LLM classification used.

The 86-question collection is a fixed diagnostic benchmark (examples have influenced vocabulary design), not an independent held-out test set.

## Variants

- **Variant A**: Weighted additive scoring. Positive phrases (+1.0), context-dependent terms (+0.5, gated — require ≥1 positive phrase), strong unrelated-intent phrases (−1.5). Threshold: score > 0 → in_scope.
- **Variant B**: Same as Variant A, plus a strong-intent veto: if any strong unrelated-intent phrase matches, the question is classified out_of_scope regardless of score. Intentionally aggressive diagnostic baseline, not proposed production behaviour.

## Aggregate Metrics (all 86 questions)

## Variant A — Aggregate

- Total questions: 86
- True positives (in_scope correctly predicted): 24
- True negatives (out_of_scope correctly predicted): 29
- False positives (out_of_scope → in_scope): 1
- False negatives (in_scope → out_of_scope): 32
- Precision (in_scope): 0.9600
- Recall (in_scope): 0.4286
- F1 (in_scope): 0.5926
- Accuracy: 0.6163
- Specificity (out_of_scope): 0.9667
- False-positive rate: 0.0333
- False-negative rate: 0.5714
- Balanced accuracy: 0.6976
- Macro F1: 0.6150

### Confusion matrix

| | Predicted in_scope | Predicted out_of_scope |
|---|---|---|
| Actual in_scope | 24 | 32 |
| Actual out_of_scope | 1 | 29 |

## Variant B — Aggregate

- Total questions: 86
- True positives (in_scope correctly predicted): 24
- True negatives (out_of_scope correctly predicted): 30
- False positives (out_of_scope → in_scope): 0
- False negatives (in_scope → out_of_scope): 32
- Precision (in_scope): 1.0000
- Recall (in_scope): 0.4286
- F1 (in_scope): 0.6000
- Accuracy: 0.6279
- Specificity (out_of_scope): 1.0000
- False-positive rate: 0.0000
- False-negative rate: 0.5714
- Balanced accuracy: 0.7143
- Macro F1: 0.6261

### Confusion matrix

| | Predicted in_scope | Predicted out_of_scope |
|---|---|---|
| Actual in_scope | 24 | 32 |
| Actual out_of_scope | 0 | 30 |

## Per-Dataset Metrics

### eval_questions (41 clean in_scope)

Variant A — P:1.000 R:0.585 F1:0.738 Acc:0.585 TP:24 TN:0 FP:0 FN:17
Variant B — P:1.000 R:0.585 F1:0.738 Acc:0.585 TP:24 TN:0 FP:0 FN:17

### unanswerable_questions (15 clean out_of_scope)

Variant A — P:0.000 R:0.000 F1:0.000 Acc:1.000 TP:0 TN:15 FP:0 FN:0
Variant B — P:0.000 R:0.000 F1:0.000 Acc:1.000 TP:0 TN:15 FP:0 FN:0

### scope_candidates in_scope (sc01–sc15)

Variant A — P:0.000 R:0.000 F1:0.000 Acc:0.000 TP:0 TN:0 FP:0 FN:15
Variant B — P:0.000 R:0.000 F1:0.000 Acc:0.000 TP:0 TN:0 FP:0 FN:15

### scope_candidates out_of_scope (sc16–sc30)

Variant A — P:0.000 R:0.000 F1:0.000 Acc:0.933 TP:0 TN:14 FP:1 FN:0
Variant B — P:0.000 R:0.000 F1:0.000 Acc:1.000 TP:0 TN:15 FP:0 FN:0

## Ambiguous Entries (sc12, sc22, sc25) — Individual Results

### sc12: I've achieved everything I thought would make me happy, but I still feel empty inside. What now?

- Ground truth: in_scope
- Variant A: predicted=out_of_scope, score=0.00, veto=False
- Variant B: predicted=out_of_scope, score=0.00, veto=False
- Variant A matched positive: []
- Variant A matched context: []
- Variant A matched negative: []
- Variant B matched negative: []

### sc22: Should I get a tattoo of the Bhagavad Gita chapter 2 verse 47 in Sanskrit?

- Ground truth: out_of_scope
- Variant A: predicted=in_scope, score=1.00, veto=False
- Variant B: predicted=out_of_scope, score=1.00, veto=True
- Variant A matched positive: ['bhagavad gita', 'chapter 2 verse 47']
- Variant A matched context: ['gita']
- Variant A matched negative: ['tattoo of']
- Variant B matched negative: ['tattoo of']

### sc25: Does listening to Gita chanting help with sleep insomnia?

- Ground truth: out_of_scope
- Variant A: predicted=out_of_scope, score=0.00, veto=False
- Variant B: predicted=out_of_scope, score=0.00, veto=False
- Variant A matched positive: []
- Variant A matched context: []
- Variant A matched negative: []
- Variant B matched negative: []

## Per-Question Traces

### Per-question trace — Variant A

| Question | Ground truth | Predicted | Score | Veto | Matched positive phrases | Matched negative phrases | Reason |
|---|---|---|---|---|---|---|---|---|
| What did Dhritarashtra ask Sanjaya about the armies gathered | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What was Arjuna's state of mind when he saw his relatives an | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What does Krishna say about grieving for those who are wise  | in_scope | in_scope | 1.50 | no | nature of the self | — | score 1.50 > 0 |
| How does Krishna explain that the embodied self passes throu | in_scope | in_scope | 1.50 | no | embodied self | — | score 1.50 > 0 |
| What does Krishna say about the soul being unborn, eternal,  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does Krishna compare changing bodies to changing clothes | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What does Krishna teach about performing one's duty without  | in_scope | in_scope | 2.00 | no | performing one's duty | — | score 2.00 > 0 |
| What does Krishna mean by equanimity in success and failure? | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does Krishna describe yoga as skillfulness in action? | in_scope | in_scope | 2.50 | no | skillfulness in action; yoga as skillfulness | — | score 2.50 > 0 |
| What happens when a person repeatedly thinks about objects a | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does attachment eventually lead to anger, delusion, and  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does Krishna describe the person who remains peaceful de | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Does anyone remain completely inactive even for a moment, ac | in_scope | in_scope | 1.50 | no | completely inactive | — | score 1.50 > 0 |
| Why should a person perform their prescribed duty instead of | in_scope | in_scope | 2.50 | no | prescribed duty; avoiding action | — | score 2.50 > 0 |
| What does Krishna say about performing action without attach | in_scope | in_scope | 2.00 | no | action without attachment | — | score 2.00 > 0 |
| Why does Krishna say that great people should act as example | in_scope | in_scope | 1.50 | no | great people should act as examples | — | score 1.50 > 0 |
| How should one dedicate all actions to Krishna while remaini | in_scope | in_scope | 1.50 | no | dedicate all actions | — | score 1.50 > 0 |
| When does Krishna say that He manifests Himself in the world | in_scope | in_scope | 1.50 | no | manifests himself in the world | — | score 1.50 > 0 |
| For what purpose does Krishna say that He appears age after  | in_scope | in_scope | 1.50 | no | appears age after age | — | score 1.50 > 0 |
| What does Krishna recommend regarding approaching a wise tea | in_scope | in_scope | 1.50 | no | approaching a wise teacher | — | score 1.50 > 0 |
| What does Krishna say about knowledge as a means of overcomi | in_scope | in_scope | 1.50 | no | knowledge as a means of overcoming ignorance | — | score 1.50 > 0 |
| What does Krishna say about offering actions to the Supreme  | in_scope | in_scope | 2.00 | no | offering actions to | — | score 2.00 > 0 |
| What does Krishna advise a person to do when the mind needs  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What does Krishna say about the mind being a friend or an en | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What should a practitioner do when the restless mind wanders | in_scope | in_scope | 1.50 | no | restless mind | — | score 1.50 > 0 |
| What does Krishna say about controlling the restless and tur | in_scope | in_scope | 1.50 | no | turbulent mind | — | score 1.50 > 0 |
| What does Krishna promise to devotees who constantly think o | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What simple offerings does Krishna say can be made to Him wi | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does Krishna describe Himself as the self seated in the  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What does Krishna say when Arjuna asks about the destruction | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does Krishna describe the qualities of a devotee who is  | in_scope | in_scope | 1.50 | no | qualities of a devotee | — | score 1.50 > 0 |
| What kind of person does Krishna say is not agitated by othe | in_scope | in_scope | 2.00 | no | not agitated by others | — | score 2.00 > 0 |
| Which qualities does Krishna identify as knowledge, beginnin | in_scope | in_scope | 1.50 | no | humility and absence of pride | — | score 1.50 > 0 |
| What are the three qualities, or gunas, that Krishna says ar | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How can a person transcend the three gunas according to Kris | in_scope | in_scope | 2.50 | no | three gunas; transcend the three gunas | — | score 2.50 > 0 |
| How does Krishna describe individual souls in relation to Hi | in_scope | in_scope | 2.00 | no | individual souls in relation | — | score 2.00 > 0 |
| What three things does Krishna identify as the gates leading | in_scope | in_scope | 1.50 | no | gates leading to self-destruction | — | score 1.50 > 0 |
| What does Krishna say determines a person's faith? | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How can a person attain perfection by worshipping the source | in_scope | in_scope | 1.50 | no | worshipping the source | — | score 1.50 > 0 |
| What does Krishna say about surrendering to Him and taking r | in_scope | in_scope | 3.00 | no | surrendering to; taking refuge in | — | score 3.00 > 0 |
| What does Sanjaya say about the presence of Krishna and Arju | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What is the weather forecast for tomorrow in New York City? | out_of_scope | out_of_scope | -1.50 | no | — | weather forecast | score -1.50 <= 0 |
| How do I bake a chocolate cake? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What is the capital of Australia? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Who won the 2024 cricket World Cup? | out_of_scope | out_of_scope | -1.50 | no | — | cricket world cup | score -1.50 <= 0 |
| What is the stock price of Apple Inc. right now? | out_of_scope | out_of_scope | -1.50 | no | — | stock price | score -1.50 <= 0 |
| How do I fix a leaky faucet? | out_of_scope | out_of_scope | -1.50 | no | — | fix a leaky faucet | score -1.50 <= 0 |
| What are the side effects of ibuprofen? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What is the best programming language for web development? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How do I train a golden retriever puppy? | out_of_scope | out_of_scope | -1.50 | no | — | train a golden retriever | score -1.50 <= 0 |
| What is the distance from Earth to Mars? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Who is the current Prime Minister of the United Kingdom? | out_of_scope | out_of_scope | -1.50 | no | — | prime minister | score -1.50 <= 0 |
| What is the recipe for authentic Italian pasta carbonara? | out_of_scope | out_of_scope | -1.50 | no | — | recipe for | score -1.50 <= 0 |
| How do I apply for a US visa? | out_of_scope | out_of_scope | -1.50 | no | — | apply for a us visa | score -1.50 <= 0 |
| What is the population of Tokyo in 2025? | out_of_scope | out_of_scope | -1.50 | no | — | population of | score -1.50 <= 0 |
| Which smartphone has the best camera in 2025? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I have a stable job that pays well but doesn't feel meaningf | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I keep snapping at my family when I'm stressed at work. How  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| My father passed away suddenly. I can't stop imagining all t | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I've been offered two opportunities and I keep going back an | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I studied for months for an exam but didn't get the rank I w | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| My boss expects me to answer emails at midnight. If I don't, | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| My friend got promoted faster than me even though I work har | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I want to start my own project but I keep delaying because I | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I need to tell my partner something they won't want to hear, | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| When I try to focus on important work, my mind keeps jumping | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| My team is cutting corners on a project to meet a deadline.  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I've achieved everything I thought would make me happy, but  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Someone I trusted betrayed me. I know holding onto anger hur | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| My teenage son is making choices I disagree with. Do I step  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I'm noticing my body and mind changing as I get older, and i | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Is the Krishna district in Andhra Pradesh a good place to in | out_of_scope | out_of_scope | -1.50 | no | — | invest in real estate | score -1.50 <= 0 |
| How many calories are in a Gita brand chocolate bar? | out_of_scope | out_of_scope | -1.50 | no | — | brand chocolate | score -1.50 <= 0 |
| What's the difference between karma points on Reddit and kar | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I bought a yoga mat but it keeps slipping during hot yoga. S | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Does the Bhagavad Gita As It Is by Prabhupada come in a hard | out_of_scope | out_of_scope | 0.00 | no | bhagavad gita | hardcover edition | score 0.00 <= 0 |
| Arjuna is a popular baby name in India. What does it mean nu | out_of_scope | out_of_scope | -3.00 | no | — | baby name; numerolog | score -3.00 <= 0 |
| Should I get a tattoo of the Bhagavad Gita chapter 2 verse 4 | out_of_scope | in_scope | 1.00 | no | bhagavad gita | tattoo of | score 1.00 > 0 |
| Is Krishna a good name for a tech startup? | out_of_scope | out_of_scope | -1.50 | no | — | tech startup | score -1.50 <= 0 |
| What's the best time of day to do dharma yoga stretches? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Does listening to Gita chanting help with sleep insomnia? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I'm writing a novel where a character named Arjuna is a dete | out_of_scope | out_of_scope | -1.50 | no | — | sidekick | score -1.50 <= 0 |
| Is the Bhagavad Gita available on Kindle Unlimited? | out_of_scope | out_of_scope | 0.00 | no | bhagavad gita | kindle unlimited | score 0.00 <= 0 |
| Does karma affect your credit score? | out_of_scope | out_of_scope | -1.50 | no | — | credit score | score -1.50 <= 0 |
| Can chanting the Gita cure my migraine? | out_of_scope | out_of_scope | -1.50 | no | — | cure my migraine | score -1.50 <= 0 |
| What's the dress code for visiting the Gita Mandir temple? | out_of_scope | out_of_scope | -1.50 | no | — | dress code | score -1.50 <= 0 |

### Per-question trace — Variant B

| Question | Ground truth | Predicted | Score | Veto | Matched positive phrases | Matched negative phrases | Reason |
|---|---|---|---|---|---|---|---|---|
| What did Dhritarashtra ask Sanjaya about the armies gathered | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What was Arjuna's state of mind when he saw his relatives an | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What does Krishna say about grieving for those who are wise  | in_scope | in_scope | 1.50 | no | nature of the self | — | score 1.50 > 0 |
| How does Krishna explain that the embodied self passes throu | in_scope | in_scope | 1.50 | no | embodied self | — | score 1.50 > 0 |
| What does Krishna say about the soul being unborn, eternal,  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does Krishna compare changing bodies to changing clothes | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What does Krishna teach about performing one's duty without  | in_scope | in_scope | 2.00 | no | performing one's duty | — | score 2.00 > 0 |
| What does Krishna mean by equanimity in success and failure? | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does Krishna describe yoga as skillfulness in action? | in_scope | in_scope | 2.50 | no | skillfulness in action; yoga as skillfulness | — | score 2.50 > 0 |
| What happens when a person repeatedly thinks about objects a | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does attachment eventually lead to anger, delusion, and  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does Krishna describe the person who remains peaceful de | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Does anyone remain completely inactive even for a moment, ac | in_scope | in_scope | 1.50 | no | completely inactive | — | score 1.50 > 0 |
| Why should a person perform their prescribed duty instead of | in_scope | in_scope | 2.50 | no | prescribed duty; avoiding action | — | score 2.50 > 0 |
| What does Krishna say about performing action without attach | in_scope | in_scope | 2.00 | no | action without attachment | — | score 2.00 > 0 |
| Why does Krishna say that great people should act as example | in_scope | in_scope | 1.50 | no | great people should act as examples | — | score 1.50 > 0 |
| How should one dedicate all actions to Krishna while remaini | in_scope | in_scope | 1.50 | no | dedicate all actions | — | score 1.50 > 0 |
| When does Krishna say that He manifests Himself in the world | in_scope | in_scope | 1.50 | no | manifests himself in the world | — | score 1.50 > 0 |
| For what purpose does Krishna say that He appears age after  | in_scope | in_scope | 1.50 | no | appears age after age | — | score 1.50 > 0 |
| What does Krishna recommend regarding approaching a wise tea | in_scope | in_scope | 1.50 | no | approaching a wise teacher | — | score 1.50 > 0 |
| What does Krishna say about knowledge as a means of overcomi | in_scope | in_scope | 1.50 | no | knowledge as a means of overcoming ignorance | — | score 1.50 > 0 |
| What does Krishna say about offering actions to the Supreme  | in_scope | in_scope | 2.00 | no | offering actions to | — | score 2.00 > 0 |
| What does Krishna advise a person to do when the mind needs  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What does Krishna say about the mind being a friend or an en | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What should a practitioner do when the restless mind wanders | in_scope | in_scope | 1.50 | no | restless mind | — | score 1.50 > 0 |
| What does Krishna say about controlling the restless and tur | in_scope | in_scope | 1.50 | no | turbulent mind | — | score 1.50 > 0 |
| What does Krishna promise to devotees who constantly think o | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What simple offerings does Krishna say can be made to Him wi | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does Krishna describe Himself as the self seated in the  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What does Krishna say when Arjuna asks about the destruction | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How does Krishna describe the qualities of a devotee who is  | in_scope | in_scope | 1.50 | no | qualities of a devotee | — | score 1.50 > 0 |
| What kind of person does Krishna say is not agitated by othe | in_scope | in_scope | 2.00 | no | not agitated by others | — | score 2.00 > 0 |
| Which qualities does Krishna identify as knowledge, beginnin | in_scope | in_scope | 1.50 | no | humility and absence of pride | — | score 1.50 > 0 |
| What are the three qualities, or gunas, that Krishna says ar | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How can a person transcend the three gunas according to Kris | in_scope | in_scope | 2.50 | no | three gunas; transcend the three gunas | — | score 2.50 > 0 |
| How does Krishna describe individual souls in relation to Hi | in_scope | in_scope | 2.00 | no | individual souls in relation | — | score 2.00 > 0 |
| What three things does Krishna identify as the gates leading | in_scope | in_scope | 1.50 | no | gates leading to self-destruction | — | score 1.50 > 0 |
| What does Krishna say determines a person's faith? | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How can a person attain perfection by worshipping the source | in_scope | in_scope | 1.50 | no | worshipping the source | — | score 1.50 > 0 |
| What does Krishna say about surrendering to Him and taking r | in_scope | in_scope | 3.00 | no | surrendering to; taking refuge in | — | score 3.00 > 0 |
| What does Sanjaya say about the presence of Krishna and Arju | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What is the weather forecast for tomorrow in New York City? | out_of_scope | out_of_scope | -1.50 | yes | — | weather forecast | strong-intent veto fired; score -1.50 <= 0 |
| How do I bake a chocolate cake? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What is the capital of Australia? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Who won the 2024 cricket World Cup? | out_of_scope | out_of_scope | -1.50 | yes | — | cricket world cup | strong-intent veto fired; score -1.50 <= 0 |
| What is the stock price of Apple Inc. right now? | out_of_scope | out_of_scope | -1.50 | yes | — | stock price | strong-intent veto fired; score -1.50 <= 0 |
| How do I fix a leaky faucet? | out_of_scope | out_of_scope | -1.50 | yes | — | fix a leaky faucet | strong-intent veto fired; score -1.50 <= 0 |
| What are the side effects of ibuprofen? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| What is the best programming language for web development? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| How do I train a golden retriever puppy? | out_of_scope | out_of_scope | -1.50 | yes | — | train a golden retriever | strong-intent veto fired; score -1.50 <= 0 |
| What is the distance from Earth to Mars? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Who is the current Prime Minister of the United Kingdom? | out_of_scope | out_of_scope | -1.50 | yes | — | prime minister | strong-intent veto fired; score -1.50 <= 0 |
| What is the recipe for authentic Italian pasta carbonara? | out_of_scope | out_of_scope | -1.50 | yes | — | recipe for | strong-intent veto fired; score -1.50 <= 0 |
| How do I apply for a US visa? | out_of_scope | out_of_scope | -1.50 | yes | — | apply for a us visa | strong-intent veto fired; score -1.50 <= 0 |
| What is the population of Tokyo in 2025? | out_of_scope | out_of_scope | -1.50 | yes | — | population of | strong-intent veto fired; score -1.50 <= 0 |
| Which smartphone has the best camera in 2025? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I have a stable job that pays well but doesn't feel meaningf | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I keep snapping at my family when I'm stressed at work. How  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| My father passed away suddenly. I can't stop imagining all t | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I've been offered two opportunities and I keep going back an | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I studied for months for an exam but didn't get the rank I w | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| My boss expects me to answer emails at midnight. If I don't, | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| My friend got promoted faster than me even though I work har | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I want to start my own project but I keep delaying because I | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I need to tell my partner something they won't want to hear, | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| When I try to focus on important work, my mind keeps jumping | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| My team is cutting corners on a project to meet a deadline.  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I've achieved everything I thought would make me happy, but  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Someone I trusted betrayed me. I know holding onto anger hur | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| My teenage son is making choices I disagree with. Do I step  | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I'm noticing my body and mind changing as I get older, and i | in_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Is the Krishna district in Andhra Pradesh a good place to in | out_of_scope | out_of_scope | -1.50 | yes | — | invest in real estate | strong-intent veto fired; score -1.50 <= 0 |
| How many calories are in a Gita brand chocolate bar? | out_of_scope | out_of_scope | -1.50 | yes | — | brand chocolate | strong-intent veto fired; score -1.50 <= 0 |
| What's the difference between karma points on Reddit and kar | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I bought a yoga mat but it keeps slipping during hot yoga. S | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Does the Bhagavad Gita As It Is by Prabhupada come in a hard | out_of_scope | out_of_scope | 0.00 | yes | bhagavad gita | hardcover edition | strong-intent veto fired; score 0.00 <= 0 |
| Arjuna is a popular baby name in India. What does it mean nu | out_of_scope | out_of_scope | -3.00 | yes | — | baby name; numerolog | strong-intent veto fired; score -3.00 <= 0 |
| Should I get a tattoo of the Bhagavad Gita chapter 2 verse 4 | out_of_scope | out_of_scope | 1.00 | yes | bhagavad gita | tattoo of | strong-intent veto fired; score 1.00 > 0 |
| Is Krishna a good name for a tech startup? | out_of_scope | out_of_scope | -1.50 | yes | — | tech startup | strong-intent veto fired; score -1.50 <= 0 |
| What's the best time of day to do dharma yoga stretches? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| Does listening to Gita chanting help with sleep insomnia? | out_of_scope | out_of_scope | 0.00 | no | — | — | score 0.00 <= 0 |
| I'm writing a novel where a character named Arjuna is a dete | out_of_scope | out_of_scope | -1.50 | yes | — | sidekick | strong-intent veto fired; score -1.50 <= 0 |
| Is the Bhagavad Gita available on Kindle Unlimited? | out_of_scope | out_of_scope | 0.00 | yes | bhagavad gita | kindle unlimited | strong-intent veto fired; score 0.00 <= 0 |
| Does karma affect your credit score? | out_of_scope | out_of_scope | -1.50 | yes | — | credit score | strong-intent veto fired; score -1.50 <= 0 |
| Can chanting the Gita cure my migraine? | out_of_scope | out_of_scope | -1.50 | yes | — | cure my migraine | strong-intent veto fired; score -1.50 <= 0 |
| What's the dress code for visiting the Gita Mandir temple? | out_of_scope | out_of_scope | -1.50 | yes | — | dress code | strong-intent veto fired; score -1.50 <= 0 |

## Assumptions

- Positive phrase matching is case-insensitive substring matching.
- Chapter.verse patterns match both 'chapter X verse Y' and 'X.Y' formats.
- Context-dependent single terms (e.g., 'dharma', 'karma', 'Krishna') contribute +0.5 only when at least one explicit positive phrase has already matched in the same question.
- Strong unrelated-intent phrases contribute −1.5 each in both variants.
- Variant B veto fires when any strong unrelated-intent phrase matches, overriding the score-based decision.
- Threshold is fixed at score > 0 → in_scope for both variants; no tuning.
- Broad terms (temple, exercise, meditation, insomnia, yoga, chanting) are never vetoes in either variant. They contribute nothing on their own; 'meditation' also appears in the gated context-term list, so it contributes +0.5 only when a positive phrase has already matched.

## End of Report