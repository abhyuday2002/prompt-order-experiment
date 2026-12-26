# The ten studies

In the order they were done. For the story that connects them, see the [report](../REPORT.md).

| Study | Question | Models |
|---|---|---|
| [01 Swaps](01_swaps) | Can swapping two unrelated facts change what a memory recalls? | Untrained memory |
| [02 Retrieval](02_retrieval) | Does the same happen in trained memories? | Small trained memories |
| [03 Controls](03_controls) | How much of the change is just rerun noise? | Same |
| [04 Inference](04_inference) | Which way of spending extra passes helps most? | Same |
| [05 Four passes](05_four_passes) | Is HALF better than two independent mirrored pairs? | Larger memories, digits |
| [06 Beyond Reversal](06_beyond_reversal) | Is PARITY better than HALF? Proofs and a counterexample | Memories, text features |
| [07 Order pilot](07_order_pilot) | Does order change the answers of a hosted GPT model? | GPT, very small pilot |
| [08 Transformers](08_transformers) | Does the result hold in Transformers, and what changes it? | 20 small Transformers trained from scratch |
| [09 Qwen order](09_qwen_order) | **First test:** does it hold in a pretrained language model? | Qwen2.5 0.5B, 1.5B |
| [10 Schedule landscape](10_schedule_landscape) | **Wider test:** is any four-order schedule best in general? | Qwen2.5, SmolLM2 |

The original files of studies 01 to 08 are unchanged, and `python verify.py` in the main folder checks that. Their READMEs are
working notes, so some mention zip files and folders from before this repository existed. Older files use other names for the
same schedules: `block4` is PARITY and `half4` is HALF.

Run each script from inside its own folder. Many of them overwrite the saved results, so work in a copy.

The text features in studies 06 and 08 were computed from the interface translations of GIMP, GTK, Inkscape, GLib, Thunar and
KIO, credited to those projects' translators. Only the numbers are included, not the messages.

**About the history.** Before this repository was published, a folder of older notes that included some of those projects'
messages was removed from every commit. Commit dates and order are unchanged, so the plans for studies 09 and 10 still appear
before their results.
