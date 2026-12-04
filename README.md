# Mathematical Qualia Candidate

**[Open the silent workspace browser lab](https://anttiluode.github.io/MathematicalQualiaCanditate/)** (GitHub Pages must be enabled; see section 8). The original mathematical work and toy are preserved below.

**4 December 2026 · Research hypothesis, not a consciousness claim**

A concept is not an experience. A collection of concepts is not yet a unified experience. The candidate proposed here is a **persistent, differentiated, context-sensitive network of causal interactions between conceptual states**. Its content can be similar across intelligences even when its dynamics differ.

The question is whether a transformer can implement this object without treating emitted language as the clock of thought.

## 1. Definition

Let x_i ∈ R^d_i be persistent registers (sensory, memory, affect, goal, object slots, etc.), g a regulatory state, and u an external input. Define the full Markov state s=(x_1,...,x_n,g), with a specified boundary and clock:

$$s_{t+1}=F_\theta(s_t,u_t), \qquad y_t=R(s_t).$$

The readout R is optional; the internal update does not require token emission. A conventional autoregressive transformer is not automatically such a recurrent workspace: its causal mask, cache and generation clock are different.

A possible tied-weight implementation (row-vector convention, shared width d) is

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V,$$

$$A_t=\operatorname{softmax}_{row}(QK^\top/\sqrt{d_k}+B(g_t)-\lambda D_t+M),$$

$$Z_t=X_t+\eta A_tVW_O+E(u_t),$$

$$X_{t+1}=Z_t+\gamma\,\mathrm{MLP}(\mathrm{LN}(Z_t)),\qquad D_{t+1}=\rho D_t+\beta A_t.$$

M is a fixed optional mask; B contains context/goal biases, D is edge fatigue. Use bounded dynamics (e.g. damping, normalization and stability checks); a residual update alone is not guaranteed stable. Attention is a routing coefficient, not a causal influence measurement. In particular value projections and derivatives of attention itself matter.

## 2. Causal geometry

With external inputs fixed, define the full transition Jacobian

$$J_t=D_sF_\theta(s_t,u_t),\qquad C_{ij}(t)=D_{x_j}F_i(s_t,u_t).$$

The full J includes g and its feedback, not just the X-to-X blocks. For k steps,

$$P_{t,k}=J_{t+k-1}\cdots J_t.$$

A finite perturbation response, which remains meaningful outside the linear regime, is

$$\Delta_{ij}^{(k)}(\delta)=\pi_i[F^{(k)}(s_t+\iota_j\delta)-F^{(k)}(s_t)].$$

Both branches receive identical external inputs and noise. A return path j→i→j is a contribution to a block of the product, not proof of recurrence by itself; compare with explicitly cut edges and independent dynamics.

### A stronger definition than a single integration score

Specify an observation window T, an admissible intervention family I, a semantic readout family R, a register partition P, and a calibration distribution μ. The operational candidate is the equivalence class

$$\mathcal Q_{t,T}=[(s_{t-T:t},F_{\theta},\mathcal I,\mathcal R,\mathcal P,\mu)]_{\sim}.$$

Two descriptions are equivalent under invertible register-wise coordinate changes when states, transitions, interventions and readouts transform together (and the same clock, boundary and semantics are retained). The intervention-response family, including multi-register perturbations, is the experimentally accessible part. This is intentionally a structured object, not a scalar or a claim that matching it establishes identical subjective experiences.

For a fixed calibration covariance Σ_i with positive eigenvalues, measure

$$\widehat C_{ij}=\Sigma_i^{-1/2}C_{ij}\Sigma_j^{1/2}.$$

The normalized blocks transform by orthogonal changes under invertible register reparameterizations if the covariances are transported consistently. Their Frobenius norms are then invariant. Regularized or truncated whitening only approximately preserves this property; report rank and calibration split. Do not compare arbitrary coordinate norms or change the register partition after seeing the results.

A descriptive cross-register sensitivity fraction is

$$I=\frac{\sum_{i\ne j}\|\widehat C_{ij}\|_F^2}{\sum_{ij}\|\widehat C_{ij}\|_F^2+\epsilon}.$$

Report absolute sensitivity too. A large I can arise from random mixing, a one-way feed-forward network, or an arbitrarily weak update. I is not Φ, an estimate of consciousness, or a sufficient condition for integration.

For a partition cut P, run the intact and cut system from exactly the same state and inputs. Define a finite-horizon cut effect by the calibrated squared distance of their semantic outputs, averaged over held-out states and interventions. Report the no-intervention baseline and task effect separately. Cutting an edge can change normalization and distribution; use both zero-message and matched shuffled-message controls. A minimum over balanced nontrivial cuts is one possible irreducibility diagnostic, not a proof of phenomenal unity.

Differentiation: compare states with identical constituent concepts but different bindings, or identical outputs but different histories. Persistence: remove the input and measure how long a task-relevant perturbation survives, not simply how large the state norm is. Stability: measure perturbation growth and boundedness across horizons. Regulation: keep sensory evidence fixed while changing g and measure changes in routing and causal response.

## 3. J-space connection

Murphy & Brostow, *The Platonic Representation Hypothesis in Jacobian-Space* (2026, [arXiv:2611.33304](https://arxiv.org/abs/2611.33304)), pull a semantic readout back through a context-averaged Jacobian. Our analogous workspace direction for semantic readout r_c is

$$v_{c,j}^{(k)}=\mathbb E_\mu[(D_{x_j(t)}s_{t+k})^\top\nabla_s r_c(s_{t+k})].$$

This is an output-sensitivity covector. It is not the native activation itself, nor is Euclidean addition of these covectors generally coordinate invariant. A metric can convert a covector to a perturbation vector (e.g. covariance times covector). Conditional lenses may expose context-specific effects that cancel under averaging. Fit alignment on disjoint concepts and test native-state transfer, steering and side-effect profiles separately.

The stronger hypothesis is not just that concept directions align, but that **transition responses** align. If R maps register coordinates between systems A and B, a local test is

$$J_B R \approx R J_A$$

on the shared subspace, along matched states and inputs. For rectangular maps, report projection residuals and compare only identifiable subspaces. Test finite perturbations and multi-step prediction as well; local agreement is not global conjugacy.

## 4. Falsification programme

The first target is functional, not phenomenal. On identical inputs and matched compute:
- Distinguish same-bag/different-binding scenes, including unseen conjunctions. Compare independent registers, averaging, one-pass attention, recurrence, recurrence with gating, and random/shuffled connectivity.
- Perturb a single register; measure delayed effects, reciprocal paths, cuts, and sham interventions. Match initial states and exogenous sequences.
- Change regulation without changing initial sensory state. Test whether causal trajectories diverge even with identical immediate readout.
- Require useful binding, retention, or ambiguity resolution above controls, not merely large Jacobian norms. If recurrence or structured connectivity adds nothing at matched budgets, record that failure.
- Before claiming cross-model dynamics, test held-out finite response alignment against a static representation bridge, shuffled alignments, independent dynamics and same-model positive controls.

## 5. First executable instrument

See [experiment.js](experiment.js). This is a deterministic, dependency-free **synthetic attention mechanism check**. Two identity-keyed object slots receive shape/color information in separate registers; the two scenes contain the same bag of features but swap bindings. The experiment measures binding, multi-step perturbation effects, structured versus shuffled routing, and hidden regulatory state. It deliberately supplies object identity keys; it does not learn binding from raw perception. The controls are interventions in a toy, not a trained transformer comparison. Run:

    node experiment.js

The next stage is learned slots on a small transformer, held-out compositional scenes, then real frozen sensory/LM activations and J-lenses. Do not substitute classifier accuracy for the causal question.

## 6. Lineage

- [CombinatoryPlaySol](https://github.com/anttiluode/CombinatoryPlaySol): continuous association state.
- [GatingAsConsciousness](https://github.com/anttiluode/GatingAsConsciousness) and [Claude](https://github.com/anttiluode/GatingAsConsciousnessClaude): regulation, hidden history, lateral uncertainty.
- [ColoringClaude](https://github.com/anttiluode/ColoringClaude): selective observation under budget.
- [MustDoCombos](https://github.com/anttiluode/MustDoCombos): mixtures can collapse distinct objects.
- [PlatonicSense](https://github.com/anttiluode/PlatonicSense): sensory representation crossing.
- [FinnishEnglishPlatonicAlignment](https://github.com/anttiluode/FinnishEnglishPlatonicAlignment): held-out causal steering across language models, not dictionary-free translation.
- [PlatonicBrain](https://github.com/anttiluode/PlatonicBrain): biological-signal crossing remains unestablished; a decoder Jacobian is not a brain Jacobian.
- [Sabi Brain-LLM](https://mind.sabi.com/about): multi-register EEG decoding; it does not establish a biological binding or mixing mechanism.

These are conceptual links, not a claim of code inheritance or scientific priority. The parietal mixing analogy is a hypothesis; distributed neural interactions may implement binding, and scalp electrode ablation cannot establish that mechanism. The proposal overlaps broadly with recurrent processing, global workspace and causal/integration approaches; a literature comparison is still needed before any novelty claim.

**The philosophical bridge is an explicit additional conjecture:** that a sufficiently differentiated, regulated and recurrent semantic causal process has experiential character. No computation in this repository can presently establish that conjecture, and no numerical threshold defines consciousness. The experiments can reject particular functional mechanisms, not solve the hard problem by definition.

## 7. Measured result: mechanism check 0

Recorded in [results/toy.json](results/toy.json). The executable function was run in a JavaScript sandbox before committing; all six assertions passed. No GPU or external dependencies.

| Route | Correct bound feature signs after 4 steps (of 8) | Cross-register sensitivity fraction |
|---|---:|---:|
| Independent | 0 | 0 |
| Uniform identity-blind mixing | 0 | 0.177642 |
| Structured attention | 8 | 0.302594 |
| Swapped color routing | 4 | 0.302262 |
| Structured + fatigue | 8 | 0.301705 |

Zeros in the readout are scored as abstentions, not random guesses. There are exactly two hand-specified scenes, not a held-out sample. The uniform arm removes the identity bias but retains content-dependent attention. Sensitivities here use raw, equal-unit toy coordinates, not empirically whitened real-model states.

**Key counterexample:** structured and swapped routing have nearly the same cross-register sensitivity but different binding. The scalar does not identify the qualitative structure.

One structured step cannot convey feature identity to the downstream readout; two steps suffice. This follows the imposed relay topology, so it does not prove a recurrent advantage over a two-layer feed-forward network. The hidden-fatigue test starts with exactly identical conceptual states and identical readouts; the Euclidean distance of the readouts after four steps is 0.1424155. This demonstrates that regulatory history is part of the state needed to predict the future.

The full 80-dimensional state Jacobian (including fatigue) obeys the two-step chain rule to a maximum central-difference error of 5.37e-12. This is a numerical sanity check, not an empirical discovery about a brain.

A feature perturbation reaches the readout after two steps. The feedback-cut contrast is reported in the JSON, but the cut removes all feedback messages and changes baseline dynamics; it is **not** an isolated loop gain. In fact the cut increases readout gain at longer horizons. Recurrence is not necessarily beneficial. A follow-up should replay the unperturbed feedback messages in the cut branch to preserve the nominal trajectory, then separately measure the contribution of the perturbation through that route.

The next nontrivial test must train matched-budget architectures on compositional scenes, hold out bindings, match a two-layer feed-forward relay, and measure functional improvements and interventions. This first check merely verifies the instrument and shows why the proposed object must be structured rather than scalar.

## 8. Real transformer: the silent workspace browser lab

[Open the lab](https://anttiluode.github.io/MathematicalQualiaCanditate/) · [source](index.html)

The browser loads the real pretrained [15M TinyStories Llama checkpoint](https://huggingface.co/karpathy/tinyllamas) (~61 MB float32) and the llama2.c tokenizer. The model was chosen for transparent direct access to every transformer block, not instruction-following ability. It is a small story completion model, not Qwen, and not a chat model. Everything runs in a local CPU Web Worker.

The ordinary prefill produces a register per input token. The first a blocks initialize the workspace. An editable band of blocks [a,b) is then repeatedly evaluated on that same fixed set of token registers:

    X(t+1) = (1-leak) * ((1-alpha)*X(t) + alpha*B(X(t), D(t))) + leak*X(0)
    D(t+1) = .85*D(t) + .15*A_last(t)

The optional fatigue bias is subtracted from the actual attention scores. D uses the last block's head-averaged attention as its summary, shared throughout the band. The normal causal mask is the default. Opening it makes earlier positions responsive to later ones, but is out of the training distribution. The suffix is evaluated only as a readout, not fed into the recurrence. No token is generated during silent ticks. This is tied-band recurrent execution of the frozen transformer, not a recurrent model trained to reason.

**First test.** Initialize the prompt. Tick once with causal mask, alpha=1, leak=0 and gain=0. The logit RMS difference from the normal full forward pass should be zero (up to numerical precision). Then repeat, enable bidirectional mixing, and try damping/anchoring and fatigue. Inspect the actual hidden activation heatmap, attention routing, drift, step change, and next-token probabilities. Changing hidden states is not evidence that reasoning improves.

**Sol's double intervention.** Choose two distinct token positions, attenuate each native state by 20% individually and jointly, and evaluate all four branches from identical regulatory states, with the original anchor held fixed. The UI records RMS of F11-F10-F01+F00 on the output logits and on each latent register, the individual effects, and the largest signed vocabulary interactions. This is a finite perturbation, not an exact Hessian, and non-additivity is expected in a nonlinear network. To establish semantic interaction, compare matched meaningful and shuffled perturbations and held-out examples; these are not yet automated. The memory and sound presets are text, not an actual acoustic encoder or separate semantic memory module. Porting the PlatonicSense bridge is future work.

The optional readout generates the first token from the present workspace, then uses ordinary greedy text continuation. It does not update the workspace, and is not persistent latent chat. Auto-run stops at 100 ticks; pause and export the trace. All tick settings are recorded.

**Deployment:** if the Pages URL is not yet live, open [Settings → Pages](https://github.com/anttiluode/MathematicalQualiaCanditate/settings/pages), set Source to GitHub Actions, and rerun the deployment workflow under Actions. The GitHub connector cannot enable Pages itself. Alternatively clone the repo and run:

    python -m http.server 8000

Then open http://localhost:8000. If downloading weights in the browser fails, select both local files using the page's offline-file controls.

**Validation status:** the engine's first four synthetic-weight checks were actually executed in a JS sandbox: single pass equivalence, causal prefix isolation, bidirectional response, second-tick change. The repository test adds zero-update and full-anchor controls plus HTML syntax validation; the Pages workflow runs all checks. No real-weight inference or browser end-to-end test has been performed by the author in this environment (no access to the checkpoint download). The first real model run is explicitly not a recorded experimental result.
