# Review of "GrAgglo: Granular hierarchical agglomerative clustering algorithm"

Journal referee report

## Summary of the submission

The paper proposes GRAGGLO, a two-stage method for speeding up hierarchical agglomerative clustering. First, the data are granulated with fuzzy c-means (FCM). Each granule becomes a vector of extensional fuzzy numbers, with the FCM centre as the core and a weighted standard deviation as the fuzziness (Eq. 17). Second, single- or complete-linkage clustering runs on the granules, using fuzzy comparison with a threshold ξ. Points get labels through their highest FCM membership (Alg. 2).

The authors claim:

- The complexity is O(XG + G³) rather than O(X³).
- The runtime is much lower than a baseline and, for large data, than scikit-learn.
- The resulting clusters are "statistically indistinguishable" from the crisp algorithm.

## Overall assessment

The topic is relevant, and extensional fuzzy numbers are an interesting formalism to bring into clustering. The authors release code, which I appreciate. However, the core algorithm is not fully specified, the baselines are weak, and the central claim of equivalent quality is not supported by the evidence. The manuscript also still contains draft material. **My recommendation is major revision.**

## Major concerns

### 1. The algorithm is under-specified at its crucial point

- `FUZZYDISTANCE`, `FINDINDICESOFTHECLOSESTGRANULES`, and `FUZZYAGGREGATION` are never defined. Neither is the fuzzy min/max used for single and complete linkage.
- It is unclear how the ξ threshold enters the search for the closest pair. The comparison operators (14)–(16) give degrees in \[0,1\] that are not transitive. Selecting a minimum from them is therefore order-dependent unless a precise rule is given. Please state the rule, how ties are broken, and whether the result depends on granule order.



### 2. The baselines make the speed claims weak

- AGGCLUS in Table 1 is slow because it is a naive O(n³) implementation. At n = 5000 it takes 97 s, while scikit-learn takes about 0.3 s (Table 2). Comparing against a deliberately naive baseline overstates the gain.
- Single linkage can be computed exactly via the minimum spanning tree, and complete linkage via nearest-neighbour chain or CLINK. The paper mentions these methods but dismisses them.
- Against scikit-learn, GRAGGLO is slower up to 10,000 points, and for 200 granules even at 20,000–30,000 (Table 2). It wins only at 40,000+, by a modest factor for G = 200. The Python-vs-compiled-code confound should be discussed.
- FCM appears to dominate the runtime, so please give a timing breakdown (FCM vs. distance matrix vs. merging).
- Complexity is described as "linear", but Table 3 and Fig. 11 show clearly superlinear behaviour for G = 200 and failure at 6M points. The authors blame memory, which is fair. The memory limitation should then appear in the abstract and conclusions, along with possible remedies such as mini-batch or streaming FCM.

### 3. The missing ablation: is the fuzziness doing anything?

The simplest competitor is crisp single/complete linkage run on the FCM (or k-means) centres, followed by the same label assignment. Also relevant are BIRCH/CURE-style two-stage methods and sample-then-propagate. Without these, nothing shows that the extensional fuzzy numbers contribute anything beyond what the granulation itself provides. By the authors' own analysis, the fuzziness mainly introduces failure modes (indistinguishable distances at high ξ). Note also that Alg. 2 assigns labels from crisp FCM memberships, so the fuzzy representation affects only the merge order.

### 4. The claim of "the same clusters" / "statistically indistinguishable" is not supported

- Non-significance with n = 6 datasets is very low power. With six datasets, the smallest possible two-sided Wilcoxon p-value is 0.031. Absence of significance is not evidence of equivalence. Please use equivalence tests (e.g. TOST) with a justified margin, and report effect sizes.
- The stated aim is to reproduce the crisp algorithm's clusters, yet the evaluation compares both against ground truth. This is uninformative where the baseline itself fails, for example complete linkage on circles (accuracy ≈ 0.56) and lagoon (0.45). Please report agreement between GRAGGLO and AGGCLUS labels directly (ARI/NMI), alongside ARI/NMI against ground truth.
- Several results show GRAGGLO differing substantially from the crisp algorithm. On lagoon, single linkage accuracy rises from 0.91 to 0.99. On blobs, complete linkage rises from 0.73 to 0.99 with 50 granules. On spheres, recall under complete linkage falls from 0.55 to 0.41. These are different clusterings, not the same ones. Attributing them to "implicit smoothing" is speculation.
- Averaging over all ξ values, relation types and runs hides the fact that some settings fail (Figs. 12–16). Also, the crisp algorithm is deterministic, yet Tables 4–9 report non-zero standard deviations for it (e.g. 0.2197 for blobs). What is being aggregated: dataset sizes, random dataset instances, or something else? Which dataset size is used in the tables? The paired structure of the tests should be explained.
- Accuracy, recall and precision need a label-matching step (e.g. Hungarian algorithm), which is not mentioned.
- The blobs result (only G = 50 recovers the small clusters) contradicts the recommendation to "avoid lower numbers of granules". It also shows the method inherits FCM's weaknesses with small or outlying clusters.
- The summary statement that GRAGGLO reduces the data "without losing information" is incorrect. Granulation is lossy.

### 5. Theoretical points on the fuzzy arithmetic need justification

- The ⋆-similarity relations are listed without stating which t-norm each corresponds to. The Gaussian relation is not transitive under the product t-norm. It requires a different t-norm (an Aczél–Alsina type). The sentence "relation that is defined as a left continuous t-norm" is also imprecise.
- Eq. (13) gives the product the fuzziness max(pₓ, p\_y). Real uncertainty in a product scales with the operands' magnitudes, so the "no spread of fuzziness" property can mean uncertainty is under-propagated rather than a benefit. The distance computation (differences, squares, root, sum over attributes) deserves an explicit discussion of what the resulting p means.
- The meaning of p differs across relations (half-support for triangular, σ for Gaussian, scale for exponential), yet Eq. (17) assigns the same standard-deviation-based p to all of them. Calibration is not discussed.
- Granules are axis-aligned per attribute and ignore covariance. This should be acknowledged as a limitation.

### 6. Real-data experiments are only qualitative

- For brightkite and gowalla, the "strict" result (one giant cluster plus singletons) is the known chaining behaviour of single linkage. It is then said that GRAGGLO is "closer to the expected result", which contradicts the goal of reproducing the strict method.
- The "expected result" (continents) is subjective, and Euclidean distance on latitude/longitude is questionable. Haversine would be more appropriate.
- A strict run on 500,000 points would need a dense distance matrix of about 2 TB. Please explain how it was run.
- Fig. 18(b)/19(b) are nearly illegible. Please provide quantitative evidence, such as agreement with a continent labelling.

### 7. Missing literature and positioning

The related work is a long list of citations on clustering families, but it omits the most relevant approaches: BIRCH, CURE, Chameleon, hybrid k-means + hierarchical methods, fast exact single linkage via MST, HDBSCAN, and prior fuzzy and granular hierarchical clustering. Statements such as "FCM has complexity O(n), which is significantly lower" compare unlike things.

## Minor issues

- The method requires G, C, ξ and the relation type, with no selection guidance. Please discuss whether a granular dendrogram is retained, since this is the main selling point of hierarchical clustering.
- The O(G³) merge loop could be reduced with a priority queue. This is irrelevant for small G, but the claim should be stated carefully.
- Experimental setup details are missing: hardware, software versions, FCM stopping criteria and the number of timing repetitions. Welch's t-tests on timings that differ by orders of magnitude add little.



## Questions for the authors

1. What is the exact definition of `FUZZYDISTANCE` and of the closest-pair search with ξ? Is the result independent of granule ordering?
2. How does GRAGGLO compare with crisp linkage on FCM/k-means centres, and with the exact MST-based single linkage?
3. What are the ARI/NMI agreements between GRAGGLO and the crisp algorithm, per parameter setting rather than averaged?
4. Can you show an equivalence test, or at least confidence intervals on the quality differences?
5. How should a practitioner choose G and ξ without ground truth?

## Recommendation

**Major revision.** The idea is promising, but the paper needs a complete algorithm specification, stronger baselines and ablations, a quality evaluation that matches its stated claims, and a thorough cleanup before the contribution can be assessed fairly.
