# Compliance gates

Machine-checked contract gates for the TrajDL tree. The self-contained gates
live here, ship with the release, and are collected by the default CI gate
(`testpaths = ["py_tests"]`, plain `pytest` — no marker, no workflow edits).

Each file below scans the tree it ships in via a repo-root anchor
(`TRAJDL_REPO_ROOT` env override, else `Path(__file__).resolve().parents[2]`).

## Shipped gates (this directory)

| Gate | Contract it holds |
| ---- | ----------------- |
| `test_assert_messages.py` | every `assert` carries a message (release code may run under `python -O`) |
| `test_c12_tolist_ratchet.py` | `.tolist()` call-site ratchet — fingerprint ledger may only shrink |
| `test_c2_fastpath_registry.py` | fast-path register — each tagged arm stays pinned |
| `test_dataset_name_constants.py` | dataset-name string literals match the registry constants |
| `test_dr1_pickle_ratchet.py` | shipped-code raw-pickle-read ratchet — sanctioned-door ledger may only shrink |
| `test_entrypoint_convention.py` | script entrypoints follow `main()` + `sys.exit(main())` |
| `test_explicit_dtype.py` | no builtin `float` alias as a numpy dtype argument |
| `test_internal_reference_exposure.py` | shipped prose cites only evidence the release itself carries (zero tolerance; the other face of the dev-pointer floors) |
| `test_internal_repr_exposure.py` | public accessors, not raw internal reprs, carry the invariants |
| `test_layer_ladder_discipline.py` | layer-ladder import/AST clauses (L4 import face) |
| `test_license_headers.py` | tree-wide Apache-2.0 header normalization is a no-op (ratchet) |
| `test_no_grad_policy.py` | inference paths keep their documented `torch.no_grad()` policy |
| `test_no_self_inheritance.py` | no class inherits from itself (import-shadowing bug class) |
| `test_pandas_free_product.py` | the product dependency set stays pandas-free |
| `test_public_language.py` | CJK-zero public surface + banned-token / dev-pointer / provenance floors |
| `test_rng_budget_pins.py` | SD-3 RNG-budget pins — default-generator draw sequence per construction face is pinned |
| `test_run_sh_param_surface.py` | benchmark `run.sh` parameter surface matches its callers |
| `test_torch_load_wall.py` | torch.load unsafe-arm closed registry — Lightning-ckpt tax, own-produced faces only, may only shrink |
| `test_translation_invariants.py` | translation passes conserve numbers / code fences / links / table shapes |
| `test_underscore_discipline.py` | private-name import and attribute discipline on the product face |
| `test_verify_oneclick_teeth.py` | the one-click verifier `verify.sh` exists, is executable on disk and in the git index, is named by the root README, and keeps its single-gate knob + fail-closed summary rule |

`_audit/` holds the checker modules the shipped gates execute
(`add_license.py`, `check_translation_invariants.py`); they are loaded through
`importlib.util.spec_from_file_location` (test code may not touch `sys.path`).

## Contributor-zone remainder (the second compliance root, not part of the release)

Split criterion: a gate ships iff at
runtime it only reads the shipped tree plus public tooling (`git`). Gates that
load contributor-zone checkers, read contributor-zone documents/registries, or
hold the banned-token scanner constants stay in the contributor zone and are run
by the contributor-zone test script. Runtime self-containment was established by
grep on 2026-12-01.

| Stay-file | Why it cannot ship |
| --------- | ------------------ |
| `test_gate_compliance.py` | loads the contributor-zone compliance checker, holds the banned-token scanner constants, guards contributor-zone AC rules |
| `test_scan_root.py` | asserts the dev zone itself exists (dev-side anchor contract) |
| `test_skip_policy_registry.py` | faces include the contributor-zone tests; reads the contributor-zone test-strategy standard |
| `test_p4_semantic_lock.py` | tool + baseline are internal-process artifacts |
| `test_tier_gate_teeth.py` | mirrors the contributor-zone tier registry against the contributor-zone standards |

The planted-violation fixtures for the C5 rules stay in the contributor zone with
their consumer `test_gate_compliance.py`.
