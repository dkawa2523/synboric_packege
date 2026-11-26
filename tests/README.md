# Test responsibilities

Tests check that declared inputs retain their meaning through native search, common evaluation, comparison and saved reuse. The [developer specification](../docs/developer_spec.md) defines the current interfaces and artifact formats. The [verification record](../docs/validation.md) identifies which runs were executed, the payloads they exercised and the limits of their evidence.

Default `python -m pytest` excludes `native`. Fast tests need the already installed numerical/test dependencies, or the existing `core` profile; they do not download checkpoints or require optional search libraries/GPU. A deselected native test is not executed native evidence.

Source tests propagate the checkout's two source roots to Python workers through `conftest.py`. Installed acceptance removes `PYTHONPATH`/`PYTHONHOME`, starts an isolated child and checks installed payload hashes. These are separate forms of evidence.

Numerical fixtures use the private numerical validator when exercising resolved coordinates directly. Public workflows declare the current problem and Study input directly. `synthetic_problem` declares public requirements over the same observations and split as the internal numerical fixture; neither input is translated into the other. Quantity helpers construct explicit current definitions and inference requests. Rejected public input reaches the strict public validator directly.

## One owner for each independent risk

| Risk | Existing owners and required evidence |
| --- | --- |
| Input, units, partitions and geometry | `test_json_config`, `test_data_selection`, `test_observation_coordinates`, `test_input_geometry`, `test_general_units`: declared meaning, contradictory input, public coordinates, Train-only preparation and lossless reduction |
| Bound execution schema | `test_frozen_input_boundaries`, `test_model_coordinate_consistency`, `test_runtime_extensions`: input/target domain, nonbox geometry, frozen unit conversion and extension identity persist from Study to Prediction; no independent schema can widen a bound record |
| Expression and parameters | `test_expression_model`, `test_domains`, `test_equation_templates`, `test_coefficient_units`, `test_unknown_unit_relations`: independent numerical values/invalid masks, fixed/free/shared identity and ambiguous units; a fit does not establish physical identification |
| Native conversion and requirements | Adapter export tests plus actual native oracles: source AST/full precision, applied constraint stage, unsupported intent before optional runtime access and native-to-portable replay. Capability description text is not proof of propagation |
| Fit, questions and uncertainty | `test_estimation_and_use`, `test_affine_likelihood`, `test_question_noise`, `test_question_comparisons`, `test_likelihood_conditions`: common read_fit rejects wrong Train/coordinates/requirements/parent, while questions, local/full scope, feasible witness and scientific evidence retain their separate meanings |
| Workflow and adoption | `test_workbench`, `test_foundation_boundaries`, `test_response_constraints`, `test_hypothesis_outputs`, `test_pipeline`: Selection before Final, unchanged sources, distinct calibration observations, explicit use and no hidden refit/reselection |
| Persistence and frozen meaning | `test_hypothesis_storage`, `test_result_handoff`, `test_model_validation_policy`, `test_unit_policy_storage`, `test_internal_release`: portable reload, integrity/interrupted writes, frozen unit policy and current data-only fixtures |
| Process and environment | `test_runner`, `test_input_review_coordinates`, `test_review_boundaries`, `test_native_completed_progress`, `test_runtime_identity`, `test_runtime_extensions`: review/worker Train equality, SDK/launcher static blocked/not_started, optional validator absence, owned stop/reap before recovery, failed/partial/OOM/timeout/no candidates and actual extension workers |
| Saved evidence and presentation | Interpretation/output tests, `test_counterexample_points`, and the existing `verify_report_runtime.cjs` and `verify_figure_renderer.cjs`: preserved equations, units, bindings, answers and rendering from saved results. Review actual figures for visual acceptance. |
| Source and release documentation | `test_internal_release`: exported figure inventory, source allowlist and lean README prerequisite/install order. Use source export to check the delivered links and figures together. |
| Observation-free mathematics | `test_formula_analysis`, `test_formula_outputs`: unvalued coefficients, original guards/quantity meaning after executable transforms, family and pointwise equality, physical coordinates, finite numerical probes and saved reuse |
| Measurement errors and finite measurement decisions | `test_eiv`: independent raw-covariance/latent-profile oracles, estimated contrasts and complete bootstrap schedules, real/virtual nuisance refitting, controlled future protocols, quantity information, corruption and failed criteria preventing a plan |
| Repeated structures | `test_stability`: exact parent Selection, complete independent sites, occurrence/covariance identities, distinct prepared binding, subnormal/reversed coordinates and saved results without Final |

These are ownership examples, not a requirement to duplicate every public workflow in every listed file. Candidate allocation belongs to `test_candidate_pool`; response-coordinate and derivative-scale counterexamples have their existing owners. Keep unique independent assertions when merging setup.

## What to delete

- Delete weak success/count smokes and field/description mirrors when a stronger owner exercises the same risk.
- When deleting an old product entry point, delete its old-input combinations and private checker tests in the **same change**. Retain the scientific invariant at the new public boundary. Do not preserve the obsolete API solely to keep its tests green.
- Do not assert how many times a parser/helper runs when the required result is a resolved AST, coordinate conversion, fixed assumption or invalid mask. Compare that meaning with an independent expectation.
- Delete obsolete artifact readers, converters, resave paths and their old-format fixtures. Generate fresh evidence in the current format.
- Keep distinct numerical counterexamples, corruption/interruption tests and genuine native oracles. Avoid removing them merely to reduce counts or accommodate a failed rewrite.


## Real native acceptance

Run `python -m pytest -m native` only with the pinned profiles and explicitly prepared assets. Do not substitute another engine, silently reduce search budgets or discard difficult rows. Synthetic native records exercise conversion; they do not prove a real native run or comparative scientific quality.

Each primary adapter needs an actual native → portable → saved/reloaded numerical acceptance with independent predictions/masks and the relevant native requirement. Common Final order belongs to the shared workflow owner; it need not be reimplemented as a weak smoke for every adapter. Installed-wheel acceptance and source tests remain separate.

`test_native_si7_units` exercises actual PySR/TorchSISSO search and PhySO Program transport; a Program check does not establish RNN training. Real PhySO search/catalog acceptance is in `test_unit_coordinates_native`. The search and Program checks retain distinct roles.

The maintained official CICO driver is `cico_acceptance.py`, called by `test_equation_evaluators_native.py::test_official_installed_cico_scope_and_saved_fit_roundtrip`, using the standard `equation-evidence --build` profile. It checks installed source/Julia worker identity, independent interval references, local/full scope, zero initial coefficients, physical-bound endpoints, curve/endpoint consistency, insufficient scan/budget, raw integrity, adoption and saved replay without Final. Obsolete result drivers are deleted; the maintained driver produces new evidence. Runtime-domain fingerprints and decision-time Final exposure belong to the existing extension/persistence and workflow owners; they do not need new test frameworks.

Performance remains a separate [benchmark responsibility](../benchmarks/README.md). Run affected representative uses rather than expanding a full cross-product of models, datasets, seeds, unit spellings and workflows.

Benchmark tests construct inputs for the current common stages. They must not mock a removed core signature to keep an obsolete runner alive. Delete old-layout collectors and their fixtures instead of maintaining a second scientific workflow.

Persistence tests use fresh fixtures for the formats defined in the [developer specification](../docs/developer_spec.md). Assert independent candidate coefficients and shared immutable provenance. Extension acceptance follows one public values-and-mask execution through evaluation, comparison and full CSV/TXT export. Reuse checks compare Prediction JSON and named result-package inputs through the common CSV entry point, including literal identifiers, units, guard failures, consumed-input hashes and row correspondence in the four-file output. Named subjects remain executable before adoption when the required files are present.
