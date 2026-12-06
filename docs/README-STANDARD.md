# Research archive documentation standard

## Purpose and source precedence

Keep the repository navigable without rewriting the historical record. The root README is a mutable index; checksum-covered study READMEs, reports, protocols, code and evidence are historical artifacts. A separately named editorial summary may improve presentation but must link to its source record. When sources disagree, use the study's authoritative corrected report and errata and disclose the discrepancy. Never silently revise a scientific result.

## Required structure for new studies

Use the [README template](README-TEMPLATE.md): title, abstract, research question, hypothesis or admission criterion, methodology, results, limitations, verification and independent review, reproduction, final disposition, attribution and references. Combine or omit genuinely inapplicable sections; do not invent missing data. Place the status near the top and provide links to primary evidence.

The root index and editorial summaries should state the research question, scope, principal finding, scientific disposition, engineering disposition and limitations using the same terminology.

## Dispositions

- **Negative:** a stated hypothesis or practical threshold did not survive the specified test.
- **Inconclusive:** available evidence or controls do not support a decisive result.
- **Mixed:** distinct endpoints have different outcomes; report them individually.
- **Superseded:** a proposal has been replaced or made unnecessary; not automatically negative.
- **Rejected at theoretical qualification:** no defensible testable extension justified experiments under the defined scope.
- **Positive / reproduced:** state the exact result and whether it concerns a new method or existing work. Reproduction is not novelty.
- **Untested / unmeasured:** evidence was not obtained. Do not substitute an estimate for a measurement.

Report engineering status separately: closed, deferred, admitted for further work or adopted, as supported by the source. A closed project may still have unresolved questions.

## Editorial rules

Use restrained Markdown, concise sections, exact units, consistent significant digits and explicit comparators. Keep sample sizes, gates, measurement conditions and uncertainty with the result. Distinguish theoretical reasoning, modelled estimates, CPU measurements and physical GPU measurements. Keep exploratory findings separate from confirmatory endpoints. Avoid universal generalization, promotional claims and inferred novelty.

Identify the research director and AI contributions as actually documented. Specify what an independent reviewer checked, recomputed or reran, and what remains unverified. Never call an independent AI review human peer review. Credit prior art and third-party implementations, preserving all license notices.

## Integrity and release checklist

1. Record the upstream base and work in a separate checkout or branch.
2. Verify public manifests and any available authoritative historical manifests before editing. Record intentionally unavailable private originals rather than claiming they were checked.
3. Leave checksum-covered records unchanged. Use additive errata and clearly labelled editorial derivatives with their own identities.
4. Review every scientific statement against the authoritative sources; verify relative links and report any unverified external links.
5. Check the changed-path allowlist, compare protected Git blobs, and rerun manifests and repository privacy/security safeguards on the proposed changes.
6. Return the exact diff, scope, receipts and limitations for owner approval. Do not publish before approval.

This standard is editorial guidance, not an amendment to any existing study's frozen protocol.
