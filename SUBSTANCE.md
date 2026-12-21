# Substance

## What an expert learns

On the paper's own released outputs, what the cost table is worth depends on how far costs spread: with costs in {1, 2, 3} the cost-blind threshold set keeps 0.874 to 0.993 of the Ratio set's gain over APS and every fully re-drawn table is a tie, but with costs in {1, 10, 100} it keeps 0.438 to 0.941, an exact table saves 33.5% to 40.6% of the threshold set's cost, and the mean advantage reaches zero once 0.23 to 0.63 of blocks are re-drawn.

## Strongest objection

The table errors are synthetic and unstructured: each wrong block takes an independent re-draw from the same spread, so at rho 1 the assumed table carries no information about the true one, and the threshold set winning there is close to a consequence of using no table at all. Real tables are more likely to be wrong in a structured way: one harm group underpriced, or costs that vary inside a block. Uniform scaling was tested but cannot move the Ratio set, by the definition of its score, so it does not answer this. The break-even points are sensitivity boundaries on the tested grid; a user cannot observe rho. All intervals are conditional on one released classifier per dataset. What the package does show, with paired units and sealed targets, is that the paper's {1, 2, 3} setting sits at the end of the tested cost-spread range where the table matters least, so the retained shares and ties measured there do not carry over to wider spreads, where an exact table saves more and a wrong one costs more.

## Auditor verdict

Accept (auditor, 14 Dec 2026, fix round 1). The cost-spread result is new, sealed before it ran (AMENDMENT-1.md), paired over 200 units per arm, checked by a second implementation (77 of 77 checks, 16 of 16 planted corruptions rejected) and by a clean rerun (357,556 of 357,556 values). All 32 claims trace to their result files. It is not thin: it answers a question the paper's tables leave open, how much the cost table is worth as costs spread. The objection above stands and is stated beside the result.
