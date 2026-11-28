# APERTURE-BasisGated v1 (new, isolated experiment)

Branch: `research/aperture-basis-gated-v1`, based on
`research/aperture-conditional-gated-v1`. This extends the explicit CG-v1
implementation; neither main nor any historical CG01--CG09 frozen plan/result
is rewritten. The old CG-v1 source warns it is a new candidate and not a
restoration of a historically missing gated checkpoint.

## Scientific hypothesis

Does per-basis **token-level** conditional gating help when the gradient-selected
K/V subspace and bounded full-matrix correction are held constant?
This is a BaFT-inspired gating ablation, **not** a reproduction of BaFT
or a new knowledge-editing result.

For each K/V site: `H=Z B`, `A=alpha R/(1+||R||_F)`,
`Hbar=H/sqrt(mean(H^2,dim=-1,keepdim=True)+eps)`, `M` is the visual mask.

- Original scalar gate: `g=sigmoid(sum(Hbar*w,dim=-1,keepdim=True)+b)`.
- Basis-diagonal gate: `g=sigmoid(Hbar * w + b)`, vectors `w,b in R^r`.
- Basis-full gate: `g=sigmoid(Hbar @ W + b)`, `W in R^{r x r}, b in R^r`.

For the two basis-level arms:
`Z_new = Z + M * ( (H @ A) * g ) @ B.T`.
Elementwise gate values are in (0,1), so
`||Z_new-Z||_F <= alpha ||M*H||_F`. Inference conditions only
on current-token projected activations, with no labels, stored support activations,
future answer content or query-outcome optimization. Original `R=0`
initialization preserves exact identity and yields zero first-step gate gradients.

For four sites and rank 16, optimized scalars (excluding stored fixed bases):
static Full 1024, scalar Gated 1092, Basis-Diagonal 1152,
Basis-Full 2112. Basis-level coordinate-specific gating does *not*
generally preserve arbitrary orthogonal subspace reparameterization invariance.

## BG01 matched comparison

The **new** BG01 case is an isolated E04-shaped ablation with unchanged
support/query split, rank 16, K/V sites, loss, alpha=3, learning rate=.05,
L2=.001 and four full-support Adam updates. Arms are:

1. Frozen
2. Static Full (no gate)
3. Original Scalar Conditional Gated
4. Basis-Diagonal Gated
5. Basis-Full Gated

The method_version is `aperture-basis-gated-v1`.
The serialized controller payload also uses the distinct format
`aperture-basis-gated-v1` for basis modes; the original scalar-gate format
`aperture-conditional-gated-v1` remains unchanged. Loader and restore both
reject cross-format or mismatched gate-mode states.
Source and run roots are frozen separately. This does not add hidden
new arms to CG04 and does not reuse previous fitted checkpoints.
All selected query populations are evaluated, with no query-based selection.
Run only predeclared support/calibration checks before query evaluation.

## CPU tests and native execution

A branch-only GitHub Actions CPU regression workflow is provided at
`.github/workflows/basis-gated-ci.yml`. Its presence is not proof of a passing
run; check the actual workflow conclusion before reporting tests as passed.


```bash
python -m pytest -q tests/test_basis_gated.py tests/test_conditional_gated.py \
  tests/test_conditional_gated_integration.py tests/test_conditional_gated_phi_probe.py
python -m compileall -q src/aperture_conditional_gated

# Adjust config asset paths for the actual machine before planning.
CFG=configs/aperture_basis_gated_v1.json
python scripts/run_aperture_gated.py plan --case BG01 --config "$CFG"
python scripts/run_aperture_gated.py check --case BG01 \
  --unit q25--camelyon17-hospital_2--n16--s0 --config "$CFG"
python scripts/run_aperture_gated.py audit --case BG01 \
  --unit q25--camelyon17-hospital_2--n16--s0 --gpu 0 --execute --config "$CFG"
python scripts/run_aperture_gated.py run --case BG01 \
  --unit q25--camelyon17-hospital_2--n16--s0 --gpu 0 --execute --config "$CFG"
```

Never run this branch in an actively training checkout or reuse a sealed run root.
Preflight, native support-only audit, source locks and fresh-process calibration
replay must succeed before query evaluation. One completed unit is not an entire
case; summarize only when the full registered population is complete.

## Interpretation

Measure macro-F1, candidate NLL, support-seed SD, per-token/per-basis gate
distribution, total state bytes, extraction+fit time and failure rates.
More gate parameters can overfit when there are 12--18 fitting examples.
No accuracy gain is predicted or claimed. There is no native VLM/GPU evidence
or automatic publication table update from merely adding this code.
