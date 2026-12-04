"""Small DeepSeek Harness compatibility vocabulary.

The two constants below are reproduced verbatim from
DeepSeek Harness `packages/core/tools/src/contracts.ts` (MIT). They provide
canonical cancellation codes for future adapters; this workbench currently
uses the pre-dispatch code for cooperative cancellation observed between steps.
See `third_party/DeepSeekHarness/NOTICE.md`.
"""

TOOL_ABORTED = 'ABORTED'
TOOL_ABORTED_BEFORE_DISPATCH = 'ABORTED_BEFORE_DISPATCH'
