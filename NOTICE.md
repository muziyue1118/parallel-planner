# Parallel Planner notices

The original Parallel Planner code and accompanying original documentation are
copyright © 2026 Parallel Planner contributors and released under the
[MIT License](LICENSE). Third-party material remains subject to its own terms.
The MIT grant does not relicense external datasets, model files, benchmark
tables, software dependencies or trademarks.

## Optional ScalePlan benchmarks

Parallel Planner v0.4 ships without the ScalePlan performance table. Default
planning uses analytical estimates. Running [the refresh script](tools/refresh_kernels.py)
explicitly fetches selected [ScalePlan benchmarks at revision 7ef065f](https://github.com/dmlc/ScalePlan/tree/7ef065f3466e1339421b4175f54da11a71153d4d/benchmarks/results)
and builds a local table. Enabling that table requires an additional setting.

ScalePlan © 2026 Yuxin Tang. The upstream project specifies
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
See its [license notice](parallel_planner/data/ScalePlan-LICENSE.txt)
and [third-party notices](https://github.com/dmlc/ScalePlan/blob/7ef065f3466e1339421b4175f54da11a71153d4d/THIRD_PARTY_NOTICES.md).
The script filters shapes and precisions, rounds rates, takes medians for
attention and grouped GEMM, and computes local collective rate maxima.
The resulting optional table carries the same CC BY-NC 4.0 notice. Preserve
attribution, license information and a description of modifications when
sharing licensed material. The license grants no commercial permission for
uses requiring the rightsholder's consent.

## Validation sources

The [offline sample](parallel_planner/data/nanotron_sample.json) records 29
selected configurations and measurements from the [Nanotron Ultra-Scale
Playbook dataset](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/tree/d58841ceda472c103c127a49a83526ec111f55d4).
The source URL and SHA-256 identify the original CSV. We could not verify a
separate dataset license at that revision. Check permissions with the source
before reusing or redistributing the data.

Other validation cases cite public reports and experiments in the
[scenario records](parallel_planner/data/published.json) and validation
materials. Observed figures are attributed to their original authors.
Predictions and error analyses are the contributors' calculations. Names
identify sources and hardware and imply no vendor endorsement.

See [data and reproducibility notes](docs/data.md) for the optional workflow.
