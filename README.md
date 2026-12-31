# textguard

**A spam classifier written from scratch: tokeniser, TF-IDF, Naive Bayes and logistic regression, no ML libraries.**

Most "machine learning projects" are three lines around `sklearn`. This one is the arithmetic: the tokeniser, the vocabulary with document frequencies, sublinear TF-IDF with L2 normalisation, multinomial Naive Bayes with Laplace smoothing in log space, and logistic regression trained with stochastic gradient descent. Then it is evaluated honestly with stratified 5-fold cross-validation on a real corpus of 5,574 SMS messages.

Pure Python 3.10+, standard library only, about 1 second to train and evaluate on the full corpus.

[![ci](https://github.com/YoussefAxiom/textguard/actions/workflows/ci.yml/badge.svg)](https://github.com/YoussefAxiom/textguard/actions/workflows/ci.yml)

## Why there is no live demo

`textguard` is a library and a command-line tool: it trains and evaluates against a local corpus file and prints JSON. There is no server to host, so the demo is the command itself - see [Use it](#use-it) below, and the real `evaluate` output above.

## Results on the SMS Spam Collection (5,574 messages, 747 spam)

Stratified 5-fold cross-validation, pooled predictions over all folds:

| model | accuracy | precision | recall | F1 | false positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| **multinomial Naive Bayes** | **0.9756** | **1.0000** | **0.8179** | **0.8999** | **0** |
| logistic regression (SGD) | 0.9582 | 0.9923 | 0.6934 | 0.8164 | 4 |

That is the real output of `textguard evaluate`, not a hand-written table:

```
$ textguard evaluate --data data/sms.tsv --model naive-bayes
{
  "model": "naive-bayes",
  "folds": 5,
  "true_positive": 611,
  "false_positive": 0,
  "true_negative": 4827,
  "false_negative": 136,
  "accuracy": 0.9756,
  "precision": 1.0,
  "recall": 0.8179,
  "f1": 0.8999
}
```

**The interesting result is that Naive Bayes beats logistic regression here**, and the README says so instead of hiding it. With ~11k sparse features and 5.5k short documents, NB's independence assumption is a strong prior, while plain SGD logistic regression needs tuning (class weights, more epochs, feature scaling) to reach the same recall. Zero false positives at 82% recall is a defensible operating point for a spam filter: it never bins a real message, and it misses one spam in five.

## Use it

```bash
python -m pip install -e .

textguard evaluate --data data/sms.tsv --model naive-bayes
textguard train    --data data/sms.tsv --model naive-bayes --out model.json
textguard predict  --model model.json --text "Congratulations! You won a free prize, call 0800123456 now"
textguard predict  --model model.json --file messages.txt
```

```
$ textguard predict --model model.json --text "Congratulations! You won a free prize, call 0800123456 now"
{"label": "spam", "score": 4.501, "text": "Congratulations! You won a free prize, call 0800123456 now"}
$ textguard predict --model model.json --text "Can you send me the slides from today's lecture?"
{"label": "ham", "score": -3.305, "text": "Can you send me the slides from today's lecture?"}
```

`score` is the log-odds of spam, so the distance from zero is how confident the model is.

## How it works

1. **Tokenise** with typed placeholders: `__url__`, `__email__`, `__money__`, `__number__`, `__longnumber__`. In spam, "call 0800…" and "win $1000" carry as much signal as the words around them, so they are kept as features instead of being thrown away. Stopwords are dropped; single characters are ignored.
2. **Featurise** with unigrams plus word bigrams (`free_entry`, `claim_now`), which is where a lot of the accuracy comes from.
3. **Build a vocabulary** keeping features that appear in at least `--min-df` documents (default 2), sorted by document frequency.
4. **Vectorise** with sublinear TF (`1 + log(count/total + 1)`) times smoothed IDF (`log((1 + N) / (1 + df)) + 1`), then L2-normalise, so long messages do not dominate. `tests/test_textguard.py` pins those numbers on a three-document corpus, so the formula in this line and the formula in `features.py` cannot drift apart.
5. **Train** either multinomial NB (Laplace `alpha=1`, all arithmetic in log space) or logistic regression (SGD, L2, 12 epochs, deterministic seed).
6. **Evaluate** with stratified k-fold cross-validation: every fold keeps the spam/ham ratio, predictions are pooled, and precision/recall/F1/accuracy are computed from the confusion matrix by hand.

## Project layout

```
textguard/tokenize.py    tokeniser with typed placeholders and n-grams
textguard/features.py    vocabulary, document frequencies, TF-IDF
textguard/model.py       Naive Bayes, logistic regression, save/load as JSON
textguard/evaluate.py    confusion matrix, metrics, stratified folds, cross-validation
textguard/cli.py         train | evaluate | predict
tests/                   22 tests, no network, tiny fixture
data/sms.tsv             the SMS Spam Collection (source and licence in data/README.md)
```

## Tests

```bash
python -m unittest discover -s tests -v    # 22 tests
```

Covered: placeholders and stopwords, bigrams, `min_df` filtering, vector normalisation, an empty vector for unknown text, vocabulary round-trip, both models separating a toy corpus, save/load round-trips preserving predictions, the sign of the decision score, confusion-matrix maths including the zero-division case, stratified folds keeping class balance and covering every index once, an end-to-end cross-validation, dataset parsing, and the CLI's train/predict/evaluate paths plus its usage error.

CI runs the suite on Python 3.10 and 3.12, re-runs the published evaluation and fails if accuracy, precision or recall drop below the documented thresholds, then trains a model and classifies a message.

## Limits, stated plainly

- The dataset is 2011-era SMS; modern spam looks different, so the numbers describe this corpus, not your inbox.
- The model is a bag of words: it has no notion of sender reputation, links, or headers.
- No calibration: `score` is a log-odds, not a probability you should quote as one.
- It is a teaching-grade implementation with tests, not a production mail filter.

## License

MIT (the dataset keeps its own terms, see `data/README.md`)

---

## بالعربي

**مصنّف Spam مكتوب من الصفر: tokeniser وTF-IDF وNaive Bayes وLogistic Regression، من غير أي مكتبة تعلّم آلي.**

معظم مشاريع الـML بتبقى ٣ سطور حوالين sklearn. المشروع ده هو الحساب نفسه: التقطيع، بناء المفردات وتكرارات المستندات، TF-IDF مع تطبيع L2، Naive Bayes بسلاسة Laplace في فضاء اللوغاريتم، وLogistic Regression بالـSGD. وبعدين تقييم أمين بـ5-fold cross-validation على ٥٥٧٤ رسالة حقيقية.

**النتائج الفعلية** (5,574 رسالة، منها 747 spam):

| الموديل | الدقة | Precision | Recall | F1 | false positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive Bayes | 0.9756 | 1.0000 | 0.8179 | 0.8999 | 0 |
| Logistic Regression | 0.9582 | 0.9923 | 0.6934 | 0.8164 | 4 |

**الملاحظة المهمة:** Naive Bayes كسب هنا، والـREADME بيقول ده بصراحة بدل ما يخفيه. على ١١ ألف feature متفرقة و٥.٥ ألف مستند قصير، افتراض الاستقلال بيبقى prior قوي، بينما SGD لوحده محتاج ضبط (class weights، epochs أكتر) عشان يوصل لنفس الـrecall. صفر false positives مع 82% recall نقطة تشغيل معقولة لفلتر spam: مش بيرمي رسالة حقيقية، وبيفلت واحدة من كل خمس.

**التشغيل**

```bash
python -m pip install -e .
textguard evaluate --data data/sms.tsv --model naive-bayes
textguard train --data data/sms.tsv --out model.json
textguard predict --model model.json --text "Congratulations! You won a free prize, call 0800123456 now"
```

**الاختبارات:** ٢٢ اختبار من غير إنترنت على fixture صغير، وCI بيعيد التقييم ويتأكد إن الأرقام مش أقل من الحدود المكتوبة.

**حدود واضحة:** الداتاسِت من ٢٠١١ فالأرقام بتوصف الكوربس ده مش إنبوكسك، والموديل bag-of-words من غير أي معرفة بسمعة المرسل أو الهيدرز، والـscore log-odds مش احتمال معايَر.

## License

MIT (الداتاسِت ليها شروطها، شوف `data/README.md`)

## Interview question

**Naive Bayes beats logistic regression on this corpus. When would you still not ship Naive Bayes?**

When the score itself has to mean something. NB's probabilities are badly calibrated - it is a ranking machine with a strong independence assumption - so a threshold of 0.9 does not mean a 90% chance of spam. With asymmetric costs (a false positive bins a real message) you want either a tuned logistic regression or NB with calibration, and you would choose the operating point from the cost ratio, not from the F1 maximum.
