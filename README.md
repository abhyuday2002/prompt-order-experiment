# Does the order of examples change an AI's answer?

**Yes, often.** I shuffled the examples in a prompt, and the AI changed its answer on **38% of questions**.

Then I tested a fix: ask four times with the examples in different orders, and average the answers.

## An example

You can teach an AI a task by showing it a few solved examples first:

> not a good movie → **negative**<br>
> the film grows on you → **positive**<br>
> *...six more like these...*
>
> and the lesson, in the end, is nothing new → **?**

The right answer is *negative*. Now watch what happens when I only move the eight examples around:

![The same eight examples in four orders. The AI answers negative, negative, positive, negative. The average is negative](figures/orders.png)

One order fooled it. The average of all four got it right. (I picked a clear example. Averaging doesn't always fix it.)

## Which four orders should you use?

There are far too many orders to try them all, so I compared three ways to choose four:

- **Random:** shuffle four times and hope for the best.
- **A simple plan (HALF):** one shuffle, the same shuffle backwards, and both again with the halves swapped.
- **My plan (PARITY):** move blocks of examples around so each order balances out the others. That's the picture above.

A good choice gives nearly the same answer whichever shuffle you start from. I call the leftover luck "wobble".

## What I found

![First test: random 100%, simple plan 65%, my plan 48%. Wider test: random 100%, simple plan 71%, my plan 71%](figures/results.png)

- **Planning beats luck.** Both plans had about 29% less wobble than random in the wider test, for the same cost.
- **My plan won the first test, then only tied** when I tried more AI models and more tasks.
- **There's no best plan for everything.** Mine was steadier in some cases, and the simple one was much steadier in another.

**In short:** if the order of your examples shouldn't matter, don't trust a single order. Average a few planned ones.

---

## Technical details

**Method.** Draw a random base order, apply four fixed position maps, average the class scores, take the argmax. Every schedule here is
unbiased for the mean over all orders, so they differ only in variance ("wobble").

```python
base = rng.permutation(len(examples))          # length divisible by 4
scores = [score([examples[i] for i in base[p]], query)
          for p in blocks(len(examples))]      # the four PARITY orders; rotations() gives HALF
answer = np.mean(scores, axis=0).argmax()
```

**Main tests against HALF, planned before seeing the results:**

| PARITY compared with HALF | Variance reduction, 97.5% interval | Verdict |
|---|---|---|
| First test, Qwen2.5 0.5B | 39.1% [32.2, 45.6] | PARITY better |
| First test, Qwen2.5 1.5B | 9.6% [0.1, 18.2] | PARITY better, borderline |
| Wider test, 7 model and task pairs | -0.2% [-5.5, 5.1] | No difference found |

The wider test used Qwen2.5 and SmolLM2 (360M to 1.7B parameters) on SST-2, TREC and SUBJ. Its average hides big differences:

![PARITY compared with HALF on seven model and task pairs. PARITY is steadier on four, two are too close to call, and HALF is much steadier on one](figures/winner.png)

**Good to know**
- The 38% counts questions where at least one of 16 orders gave a different answer, averaged over the seven pairs in the wider test.
- Averaging four orders was about 3 points more accurate than using one. The choice between the two plans made no clear difference to accuracy.
- The wider test's other main comparison, with a third plan called Recursive, also [found no difference](REPORT.md#12-wider-test-35-schedules-four-models-three-tasks).
- The models are small and seven pairs is few. Some pairs have little data.
- Averaging over orders is not a new idea. See [related work](REFERENCES.md) and the full list of [limits](REPORT.md#limits).

**Read more:** [full report](REPORT.md) · [all ten studies](experiments) · plans for the [first](experiments/09_qwen_order/PROTOCOL.md) and
[wider](experiments/10_schedule_landscape/PROTOCOL.md) test · [paper draft](papers/Beyond_Reversal.pdf) (early, not yet updated)

## Run it yourself
Python 3.12, no GPU needed.
```bash
pip install -r requirements-cpu.txt
python verify.py                 # check the saved results
python figures/draw.py           # redraw the figures
```
To run the models again, follow the steps in each study's folder.

Code and results are under the [MIT License](LICENSE). The paper drafts (everything in `papers/`, and any other PDF) are not
covered by it, and all rights to them are reserved.

Built with AI assistance (ChatGPT and Claude Code).
