# CUDA silent workspace — Sol, December 4, 2026

**Real frozen Qwen3-1.7B, not a new toy model.** This is a separate instrument beside Astra's browser experiment. The default 28-block, 2048-wide checkpoint is the same family used in PlatonicSense. It runs locally on PyTorch with CUDA and the Hugging Face model cache. No model is downloaded if the checkpoint is already cached and `--local-files-only` is used.

## Run (Windows CMD, RTX 3060 12 GB)

From the repository root:

```bat
python3.13 cuda_workspace/run.py --self-test
python3.13 cuda_workspace/run.py --local-files-only --cases 2 --steps 4
python3.13 cuda_workspace/run.py --local-files-only --cases 16 --steps 8
```

If the cache is missing the model or tokenizer, remove `--local-files-only`. Use the CUDA PyTorch installation you already have; the reference Transformers API is 4.57.6. No need to replace a working CUDA installation. If an API mismatch occurs, install `transformers==4.57.6` in a separate environment. FP16 weights are roughly 3.4 GB decimal; actual CUDA allocation is higher, so don't run simultaneously with another big model. The script refuses to run on CUDA if PyTorch cannot see it. No training, gradients, or KV cache.

For an interactive-style free prompt (reports top 5 tokens at every silent step):

```bat
python3.13 cuda_workspace/run.py --local-files-only --prompt "Yesterday the dog was friendly. Today a dog barked. The child felt" --steps 20 --modes causal bidi fatigue --out cuda_workspace/results/dog.json
```

This is a fixed prompt inspection, not a chat loop. No words are appended during recurrence. `--start 8 --end 16` selects blocks 8 through 15 (zero-based). `--alpha .25 --anchor .15` sets damping and anchoring; RMS matching is on by default. Use `--no-rms` only as a control. The model weights stay frozen. All output is JSON and written atomically after each completed case.

## The actual operation

Capture native Qwen layer arguments, including rotary positions and causal masks, then replay selected blocks without a KV cache. Let B be the selected block band, x0 its original input and x the persistent sequence-position state. At every step read the state through B and the unchanged causal suffix. The next entry state is a damped interpolation between x, RMS-matched B(x), and x0. **Step zero is the ordinary forward computation for the causal/text arm.** Every native prompt must pass a full-vocabulary logit/argmax replay-parity test or the run aborts. The recurrence adapter is not trained; no guarantee that its states remain in distribution.

- causal: recurrent band with stock causal masking. Earlier positions cannot read later ones.
- bidi: experimental full bidirectional mask *inside the band only*, with native positions and causal suffix. Step zero is already a mask intervention; compare the change from its own step zero as well as native causal.
- static: repeat the same band/readout from the initial state at each tick, matching layer-call count without retaining updates.
- fatigue: optional exploratory gate on persistent **state updates**, based on local agreement of consecutive update directions. This is not attention fatigue and does not have a matched shuffled-gate control yet; do not infer fatigue-specific benefit.

All default arms call the same number of layers per trajectory at matched prompt length. Readout passes are diagnostic work; this is not yet a matched-FLOP chain-of-thought comparison. Replaying a band is not equivalent to adding native transformer depth.

## First test: mutual conditioning in native and transplanted states

16 hand-authored contextual rule/observation scenarios, four conditions each, balanced A/B labels. Every scenario has a memory rule, perception slot and answer position. Swap which letter the rule assigns and swap the observation. The correct answer depends on both. This deliberately simple task tests semantic binding and retention under extra computation, not broad reasoning.

1. Text arm: ordinary native prompts for all four combinations. Record stock output and replay.
2. Patch arm: at the band entry, keep every reference position fixed except the selected memory and/or perception spans. Each active register comes from a different single-factor donor, with the other factor at reference. The joint patch has never been processed jointly by the prefix. Require exact aligned token positions and identical tokens outside the slots; otherwise skip the patch arm, not the text arm. Native text is the positive control for the receiving model's task competence.

The output includes per-step A/B logit margins, top-five tokens, relative state drift, state cosine, RMS and interaction S = F11 - F10 - F01 + F00 in A/B margins and in the last-position band residual. Positive signed interaction is expected for the designed task. A nonzero residual S alone is not evidence of useful semantic integration. Accuracy is among A/B, not unrestricted generation; full-vocabulary top token is recorded separately.

**Success criterion:** report accuracy and correct margins at every step, particularly paired changes relative to step zero. A more interesting result is when the patch arm recovers the appropriate joint interpretation without destroying previously correct cases. Compare causal vs bidi vs static, and do not choose a winning horizon on this same suite and call it a held-out result. Add new independently written tasks and fixed hyperparameters before making any generalization claim.

**Limitations:** no acoustic EEG bridge yet; perception here is a native textual register, not actual sound. No trained recurrent controller, no adaptive stopping, no evidence of subjective experience. Reference-position patching can be out of distribution; bidirectionality changes the model's training mask. The first experiment intentionally isolates recurrence and semantic interaction before adding learned or real sensory registers. Run time and memory are not measured here. No actual pretrained weights have been executed by Sol in the coding environment. The built-in self-test covers tensor arithmetic only. Native parity is an on-machine runtime check; do not treat it as already passed.

See the parent mathematical definition and browser lab for the previous work. Keep their results separate from this experiment.
