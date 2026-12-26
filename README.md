# Shuffle the examples in an AI prompt and its answer can change. Which four shuffles should you average?

**Planned shuffles beat random ones, but no single plan always wins.** I designed one called PARITY. It looked like a
clear winner in my first test, then only tied with a simpler plan in a wider one.

| Wobble left after averaging four orders | First test | Wider test |
|---|---|---|
| Four random orders | 100% | 100% |
| HALF, a simpler plan | 65% | 71% |
| **PARITY, my plan** | **48%** | **71%** |

"Wobble" is how much the model's score still depends on the luck of the shuffle. Lower is better. I report both tests,
and found a likely reason why the winner changes.

*New here? The next few sections need no background. [Technical details](#technical-details) start further down.*

## What it looks like

You can teach a language model a task by putting a few solved examples in front of your question. The order of those
examples shouldn't matter, but it does.

Here the model has to say whether this film review is positive or negative: *"and the lesson, in the end, is nothing new."*
It sees the same eight examples every time.

![Four orders of the same eight examples. The model answers negative, negative, positive, negative, with a 47%, 12%, 84% and 38% chance of positive. The average is 44% positive, so negative](figures/orders.png)

One order gets it wrong with 84% confidence. Averaging the four gets it right, though only just. I picked this example because
it shows the problem clearly. Averaging doesn't always rescue the answer.

**How common is this?** In the wider test, reordering the same 16 examples changed the answer for **38% of questions**, on
average across seven combinations of model and task.

**Why it matters:** a system that sorts messages, flags content or grades answers this way can change its mind for no
good reason. Averaging over every possible order would fix that, but 16 examples have about 21 trillion orders.
You can afford maybe four.

## The idea

Four random shuffles can all lean the same way by bad luck. A planned set can be built so that the leanings cancel.

- **HALF** uses a shuffle, its mirror image, the same shuffle with its halves swapped, and the mirror image of that.
- **PARITY** starts from a shuffle too. It has three possible moves: swap the halves, swap the quarters inside each half,
  or reverse each quarter. Each new order makes exactly two of them. The picture above shows the result.

Both cost the same: the model reads the examples four times.

## What happened

![Bar charts of wobble left, with four random orders at 100%. First test: two mirrored pairs 90%, HALF 65%, PARITY 48%. Wider test: 79%, 71%, 71%](figures/results.png)

- **Planning helps.** In the wider test, both plans left about 29% less wobble than four random orders, for the same cost.
- **PARITY won the first test**, clearly on one model and only just on the other.
- **In the wider test it tied with HALF.** More models and more tasks removed the advantage.
- **Accuracy is a separate story.** Averaging four orders beat using one by about 3 points. Which plan
  you use made no clear difference.

## Why there is no single winner

![PARITY compared with HALF on seven combinations. PARITY is steadier on four, two are too close to call, and HALF is much steadier on one](figures/winner.png)

The tie hides large differences. PARITY was steadier on four combinations, and HALF was more than twice as steady on one.

A likely reason is that models are sensitive to order in different ways. HALF includes each order's mirror image, so it
cancels any lean that flips when the examples are read backwards. It won where that kind of lean was strongest. PARITY cancels
a different mix.

I noticed this after seeing the results, so it is a likely explanation, not a proven one.

---

## Technical details

**Question.** For exchangeable in-context examples, which four permutations give the lowest-variance estimate of the
model's mean score over all permutations?

**Method.** Draw a uniformly random base order and apply a fixed set of position maps to it. Reset the model for each pass, average
the class scores, then take the argmax. Every order is uniform on its own, so all the schedules here are unbiased for the same
mean and differ only in variance. In code, using [`orders.py`](experiments/06_beyond_reversal/orders.py):

```python
base = rng.permutation(len(examples))          # length divisible by 4
scores = [score([examples[i] for i in base[p]], query)
          for p in blocks(len(examples))]      # the four PARITY orders; rotations() gives HALF
answer = np.mean(scores, axis=0).argmax()
```

**Why some orders cancel.** Treat the three moves as on/off switches, which gives eight orders. The variance of any balanced
four-order half equals the variance of all eight plus the energy of one leftover interaction. HALF leaves the interaction between
the last two switches, PARITY leaves the three-way one. So PARITY wins exactly when the three-way interaction is smaller. With 16
examples and four switches, sixteen passes score 35 different four-order schedules at once.

| | First test ([study 09](experiments/09_qwen_order)) | Wider test ([study 10](experiments/10_schedule_landscape)) |
|---|---|---|
| Models | Qwen2.5 0.5B and 1.5B | Qwen2.5 0.5B and 1.5B, SmolLM2 360M and 1.7B |
| Tasks | SST-2 | SST-2, TREC, SUBJ |
| Examples per prompt | 8 (16 as a secondary test) | 16 |
| Questions | 800 per model | 1,725 in total, 28 to 620 per combination |
| Random starts per question | 2 | 2 |

**The main tests were committed before the results were seen:**

| Planned test | PARITY's variance reduction, 97.5% interval | Verdict |
|---|---|---|
| Against HALF, Qwen2.5 0.5B | 39.1% [32.2, 45.6] | PARITY better |
| Against HALF, Qwen2.5 1.5B | 9.6% [0.1, 18.2] | PARITY better, borderline |
| Against HALF, seven combinations | -0.2% [-5.5, 5.1] | No difference found |
| Against Recursive, seven combinations | -0.7% [-3.9, 2.4] | No difference found |

Recursive is a third planned schedule. With 8 examples it is the same as PARITY.

**Where it started.** The project began with small models trained from scratch. On a memory model holding 128 facts, PARITY had 31.7% less
variance than HALF and was 0.96 points more accurate. On small Transformers the advantage fell from about 9.3% to
1.3-1.6% when attention was made to favor nearby items. Both are in the [full report](REPORT.md).

**What a careful reader should know**
- **The wider test is uneven.** One combination has only 28 questions because its machine stalled, and another covers two of its four
  answer types. Leaving either out does not change the conclusion.
- **Seven combinations is few**, and one of them (SmolLM2 360M on SUBJ) drives HALF's side of the tie. Without it, PARITY is 12% better
  on average.
- **The models are small**, 360 million to 1.7 billion parameters. I have not tested larger ones.
- **"First test" averages two very different results**, 39% and 10%.
- **Accuracy was not measured for four random orders**, so I can't say that planning improves accuracy over random shuffles.
- **The ingredients are not new.** Mirrored orders and this kind of balanced design are established, and others average over
  example orders too. See [related work](REFERENCES.md).
- **Only use this when order carries no meaning.** Don't shuffle a conversation or a timeline.

**Dig further**

| File | What's in it |
|---|---|
| [REPORT.md](REPORT.md) | The whole project, from the first memory experiments to the wider test |
| [experiments/](experiments) | All ten studies, with code, results and a guide |
| Plans: [first test](experiments/09_qwen_order/PROTOCOL.md), [wider test](experiments/10_schedule_landscape/PROTOCOL.md) | What I decided before seeing the results, and the changes made along the way |
| [Paper draft](papers/Beyond_Reversal.pdf) | An early draft with the proofs. It predates both tests above and still needs updating |

## Run it yourself
No GPU needed; everything here ran on CPUs. Use Python 3.12.
```bash
pip install -r requirements-cpu.txt
python verify.py                 # check the original files and re-check the saved results
python figures/draw.py           # redraw the figures above
```
To recompute the two main tests from the saved model scores:
```bash
(cd experiments/09_qwen_order && python analyze.py)
(cd experiments/10_schedule_landscape && python analyze.py)
```
Collecting new scores also needs `torch`, `datasets` and `transformers>=4.45,<5`. The commands are in each study's folder.

Built with AI assistance (ChatGPT and Claude Code).
