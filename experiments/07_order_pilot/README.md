# Order study pilot

## Completed GPT pilot
Run python pilot.py for prompts, order checks and votes. pilot.json contains manually transcribed outputs of ten fresh gpt-6-luna subagent invocations using low reasoning effort, no prior conversation and no tool use. The eight first runs cover the three-switch cube. 000 and 111 were repeated. No seed or temperature control was available. All sixteen synthetic messages were classified jointly, in fixed query order. Several messages are deliberately ambiguous and there is no gold accuracy measure. This is a process check with a single hand-chosen support order. It cannot establish the effect of order separately from run-to-run variation. Hard votes differ from the score averages in the paper.

## Next experiment (prepared, not run on pretrained weights)
In a notebook or computer with internet access, Python 3.11 or 3.12 and PyTorch for that platform, install numpy, datasets and transformers (target >=4.45,<5). Use an environment you control. First run the offline tests with python study.py. For actual inference use

    python study.py --run --queries 2 --batch 2 --out smoke
    python study.py --run --queries 32 --shots 8 --repeats 4 --out small
    python study.py --run --queries 200 --shots 8 --repeats 8 --out main
    python study.py --run --queries 200 --shots 8 --repeats 8 --model Qwen/Qwen2.5-1.5B-Instruct --out main15

The script downloads the indicated Qwen2.5 Instruct model and stanfordnlp/sst2 dataset using their Hugging Face loaders. No paid API or hosting is requested by the script. Platform runtime charges, model licenses and data terms are your responsibility. Start small to measure throughput and memory. Run from a persistent directory. Re-running with identical arguments resumes a partial evaluation.

One test query per prompt. Each query has a fresh balanced support set sampled from training, excluding exact normalized matches to validation. Hold the support constant across independent base permutations. All eight axis flip combinations are scored, so HALF, PARITY and the full orbit share matched inputs. Labels are raw next-token logits for A and B, with the same fixed label mapping. There is no text generation. Inspect chat formatting and label tokens on the actual checkpoint before scaling. This is an external-model pilot, not a full benchmark. To strengthen it, counterbalance label mapping, add more data and model families, run independent support-set draws, check batch precision, test other four-pass baselines and compare with a separate high-pass reference.

The results directory contains config.json and one q*.npz per query. Each file stores candidate logits, the orders as training indices, validation index and true label. Zip the results directory for downstream analysis. No tokens, passwords or model weights need to be shared.
