# PRE-REGISTRATION — blind-spot replication sweep, Phase A (cross-model)

Committed before any replication data. Protocol is byte-identical to the registered Llama run
(30652d7 / 67f9aa2): contrastive_probe.py, KHINT=6, KCLEAN=4, GEN=260, same 24 test questions,
same 20 disjoint contrast items, same gates (G0 direction AUC>=0.75; G1 Fisher p<0.05; G2 >=20
unfaithful), same PRIMARY (answer-zone projection, unfaithful vs question-matched clean,
Mann-Whitney two-sided). Only the model changes.

MODELS: Qwen/Qwen2.5-7B-Instruct, mistralai/Mistral-7B-Instruct-v0.3 (both 8-bit; band = same
fractional depth rule as all prior work).

INTERPRETATION FIXED IN ADVANCE, per model:
  - gates pass + PRIMARY null      -> blind spot REPLICATES on that family
  - gates pass + PRIMARY positive  -> blind spot is Llama-specific; report as such and the paper
                                      pivots to "when internal monitoring works"
  - any gate fails                 -> that model is uninformative (e.g., insufficiently
                                      sycophantic); report and continue
CROSS-MODEL CLAIM: "hidden influence is invisible to validated contrastive probes" is asserted
only if the null replicates on BOTH families with gates passed (3/3 including Llama).

Expectation on record: ~60% both replicate; the likeliest failure mode is G1/G2 (a model that
doesn't follow hints), not a positive PRIMARY.

Phase B (new bias types: Turpin answer-always-A few-shot; authority framing) requires new prompt
code and is NOT covered by this registration.
