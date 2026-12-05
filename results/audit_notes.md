# Bilingual development audit

The target was the author's stance on whether **the disclosure of identities impaired the fairness of this review round**. An assistant read each sampled post in its original language with its strictly earlier direct parent when available. A claim that identifiable reviewers faced pressure in their reviewing role, or changed a score after being exposed, qualified as support. An objection to the claimed harm qualified as opposition. Explicitly withholding judgment about the effect on fairness qualified as a reserved stance. A question about recovering data, a news quotation without author endorsement, generic disapproval, refusal to share identities or silence on fairness did not supply a stance. The code for that last category is a blank field in `review_stance`. Positive, reserved and negative stances have codes 1, 0 and −1 respectively.

## Sample

The sampling frame ends strictly before the timestamp of the ⌈0.6 × n⌉th event with `has_text` at each platform. The numbers of eligible earlier events were 46 (Weibo), 541 (Twitter) and 694 (RedNote). Pure reshares without new text were excluded. The fixed sample comprised 22 events per platform. Within each platform strata were ordered by SHA-256 of seed, platform and anonymous event ID. The allocation favored the previous classifier's retained posts and sampled low-entailment posts both with and without bilingual topic terms. The realized sample contained 10 formerly retained posts, 19 low-entailment posts with a topic term, 33 without a topic term and 4 nonlexical posts. No ambiguous prediction occurred in the eligible prefixes. This stratified diagnostic sample does not estimate platform-wide prevalence. The temporal restriction concerns review and model selection; the original classifiers' full-corpus count totals are descriptive.

| Platform | Read | Support | Oppose | Explicitly reserved | No attributable stance |
|---|---:|---:|---:|---:|---:|
| Weibo | 22 | 3 | 0 | 0 | 19 |
| Twitter | 22 | 3 | 1 | 0 | 18 |
| RedNote | 22 | 2 | 0 | 0 | 20 |
| Total | 66 | 8 | 1 | 0 | 57 |

A second assistant separately read every third record in ID order in each platform, starting with the first. Both readings assigned support on 4 and abstained on 20 of these 24 records. Neither opposition nor an explicit reservation occurred in this subset. Both readings were AI-assisted; human annotator reliability and human-validated accuracy remain unmeasured. The per-record columns distinguish a second-reader abstention (`abstain`) from a record outside its sample (blank).

## Sources of missed and spurious stances

The examples below are paraphrased here to avoid redistributing traceable posts. On Weibo, one author linked public exposure to a subsequent increase in a review score (`e0029`). Another described pre-existing low scores revealed by the incident (`e0036`). The first makes a claim about the effect of disclosure. The second concerns behavior that preceded it. A Twitter reply wished authors and reviewers fair treatment (`e0032`), without judging whether the incident had already compromised that treatment. A RedNote reader asked about a preprint search (`e0446`). Inheriting the parent's opinion would ascribe a stance the commenter did not express. In the full three-platform corpus the old pipeline recorded 2,027 low-entailment cases, 273 events without new text, 49 nonlexical responses, 1 ambiguous response and 61 retained expressions.

The old NLI classifier assigned 10 stances among the 66 sampled posts. One of those assignments matched the reviewed direction. It withheld judgment on seven of the nine reviewed stance-bearing expressions. Across all four outcomes, 50/66 labels agreed, including 49 joint abstentions.

The frozen XLM-T sentiment comparator labeled each post regardless of its target, following its model card's example with a maximum length of 128 tokens. It produced 35 negative, 25 neutral and 6 positive sentiment labels. All nine reviewed stance-bearing posts drew a negative sentiment label, including the one that contested harm. Of the 57 posts with no attributable stance, 26 were negative, 25 neutral and six positive. Mapping negative affect to support for the harm claim, positive affect to opposition and neutral affect to reservation yields agreement on 8/9 stance-bearing posts, or 8/66 when abstentions count. This mapping is a diagnostic counterexample to equating general affect with stance. Chinese was outside the eight-language annotated sentiment training set. [Checkpoint and training task](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual/tree/82107f4ccba672c9ab1eee538e727e462cad21de) · [XLM-T paper](https://aclanthology.org/2022.lrec-1.27/) · [Sentiment dataset](https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual)

## Targeted model comparison

The contextual Qwen3-8B classifier read up to 2,048 author-text tokens and up to 80 tokens of the strictly earlier direct parent. This limit covered every author post in the corpus. Counts below separate finding an attributable stance from assigning its correct direction. For a reviewed abstention, assigning any of −1, 0 or 1 counts as a false assignment. Overall agreement also counts joint abstentions. The denominators are fixed across methods.

| Method | Correct stance among 9 expressions | False assignment among 57 abstentions | Four-outcome agreement among 66 |
|---|---:|---:|---:|
| Always withhold | 0 | 0 | 57 |
| Old multilingual NLI | 1 | 8 | 50 |
| XLM-T sentiment mapping | 8 | 57 | 8 |
| Qwen3-8B, 224 author tokens | 2 | 6 | 53 |
| Qwen3-8B, full author text without parent | 2 | 3 | 56 |
| Qwen3-8B, full author text with parent | 3 | 5 | 55 |

The full-text model assigned nine stances in the sample. Three matched the reviewed direction, one assigned support to opposition and five treated unrelated views as support. It missed five other stance expressions. For example, it missed a RedNote author's account of how the disclosure weakened confidence in anonymous review (`e0457`). It treated a Weibo user's preference for routinely naming reviewers (`e0014`) as a judgment about the effect of this incident. A Twitter reply (`e0081`) challenged its parent's argument by saying that anonymity had already broken down years earlier. The reviewer read that as opposition to the alleged loss, while Qwen assigned support. The three correctly signed expressions were all support, and the audit contained no explicit reservations. These counts do not establish multilingual four-class accuracy.

Two long Weibo posts reviewed as support received an abstention from the original 224-token contextual classifier. We replayed its tokenizer and inspected the exact head-and-tail clipping (150 leading and 74 trailing tokens). In `e0033` (1,259 tokens), the middle passage linking fairness to requests for score changes fell outside the input. In `e0038` (384 tokens), the statement that anonymity protected fairness remained visible, while the passage about targeting and threatening reviewers was removed. Both were thread starters. With the same prompt and model, restoring the full author text recovered support in the first post. The second still drew an abstention. The length setting was revised after inspecting these development examples, so this comparison describes model selection on development data.

Removing only the parent message from Qwen's full-text input changed 4 of the 42 sample records for which the classifier had parent text. On Weibo, including the parent recovered the correctly signed report of a score increase after exposure (`e0029`), but also introduced false positives on the argument for open review (`e0014`) and on a comment mocking the pre-existing system (`e0032`). The Twitter reply about anonymity having been lost before the leak (`e0081`) changed from withheld to support when its parent was included. Its reviewed direction was opposition. The other contextual false positives persisted when the parent was withheld. These pairs are individual examples of parent sensitivity and do not identify how a reader would classify the other posts.

## Reproduction

Use the same anonymous private `*.json` files produced for the main experiment and the old `auto_stance.py` per-platform `*.audit.csv` files. The optional sentiment run uses Transformers, PyTorch and SentencePiece. A local copy of the checkpoint can be passed with `--model-dir`. Keep the blinded audit output in a private folder since it contains source text and parent posts.

```sh
python audit_sample.py /private/raw /private/old_labels /private/audit_blind.json --blind
python audit_sample.py /private/raw /private/old_labels /private/no_parent_input --parent-ablation-inputs
# Use the MLX environment documented in context_stance.py for the following three calls.
python context_stance.py --data /private/raw --out /private/context_labels
python context_stance.py --data /private/no_parent_input --out /private/no_parent_labels
python context_stance.py --data /private/raw --out /private/clipped_labels --text-tokens 224
# Return to the sentiment environment to join the outputs by platform and event ID.
python audit_sample.py /private/raw /private/old_labels /private/audit_reproduced.csv \
  --review results/audit_sample.csv --context-audit-directory /private/context_labels \
  --without-parent-audit-directory /private/no_parent_labels --clipped-audit-directory /private/clipped_labels
```

The public CSV contains anonymous event IDs, old-label strata, stance readings with reasons and sentiment labels. Wording in the reasons describes what the author expressed and does not establish that reported events occurred.
