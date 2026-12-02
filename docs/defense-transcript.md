# Link Prediction Three Ways on ogbl-collab

**Team 8 · Six-minute defense · Three slides**

The speaker slots follow the three slide topics. Rehearse the full script at a conversational pace. The Q&A follows the talk.

## Slide 1 · Predicting future co-authorship · 0:00–1:35

Imagine two researchers who have never published together. They might share collaborators, work on related topics, or be connected through a longer chain of authors. Can we use information available before 2019 to rank the pairs that actually publish together that year?

We study this on ogbl-collab, an Open Graph Benchmark dataset with about 236,000 authors. A collaboration record tells us which two authors published together, when they did it, and how many papers they wrote together that year. The benchmark also provides a 128-dimensional text vector for each author.

We build the training graph from collaborations through 2017. The 2018 split is for validation. The test asks us to rank 46,329 positive pairs from 2019 against a fixed pool of 100,000 random pairs. Some positives are repeat collaborations, and some are first-time pairs. We care about both, because a method that works well for returning collaborators can still struggle with first-time pairs.

The main measure is Hits at 50. We find the fiftieth-highest score among the negative pairs. Then we count how many positive pairs score strictly above it. This rule makes ties important. I’ll hand over to explain what each method uses to produce a score.

## Slide 2 · One temporal split, three kinds of signal · 1:35–3:25

Common Neighbors counts the authors a pair has in common. Adamic–Adar uses the same neighbors and gives less credit to highly connected ones. A shared collaborator with a small network can be a more specific signal than a hub. We also try breaking Common Neighbors ties with Adamic–Adar.

Node2vec samples random walks over the training graph and learns one vector per author. We freeze those vectors before fitting the link decoder. GraphSAGE starts with author text features and learns to aggregate neighboring features in three layers. The features-only MLP gives us a text baseline. All three learned systems share a decoder that takes the elementwise product of two author vectors. Node2vec and GraphSAGE differ in both their representations and the inputs available to them, so we call this a system-level comparison.

The binary graph is an explicit topology-only ablation. We preserve the original years and paper counts and use those counts in a weighted heuristic check. Our validation-locked pipeline gives each learned method nine candidate configurations. It uses only 2018 Hits at 50 to choose configurations, patience values and stopping checkpoints, writing all three choices before opening the test stage. That sweep is pending, so the learned numbers on the last slide are exploratory seed-zero results.

## Slide 3 · AA led overall, GraphSAGE found different pairs · 3:25–5:40

The exploratory comparison shows why the bucket analysis matters. Binary Adamic–Adar reaches 52.40 percent Hits at 50. Node2vec reaches 49.21 percent, and GraphSAGE reaches 46.91 percent. Adding paper counts to Adamic–Adar raises the deterministic score to 53.00 percent. These headline values tell us how many positives each method finds at its own cutoff.

Now look at which positives they find. Binary Adamic–Adar gets 5,418 pairs that GraphSAGE misses. About half have exactly one common neighbor. This is a concrete case where a local heuristic picks up useful evidence. GraphSAGE gets 2,873 pairs that Adamic–Adar misses. Of those, 2,559 have zero common neighbors. A two-hop overlap score has no signal there, while GraphSAGE can use each author’s own features and neighborhood.

The 2018 graph gives another comparison. Keeping the same GraphSAGE weights and adding 2018 collaborations at inference raises the recorded score from 46.91 to 53.04 percent. That measures the benefit of a newer snapshot for this exploratory run. We keep the bucket definitions based on the training graph so the cohorts stay comparable.

Our conclusion is that Adamic–Adar is a strong baseline, especially for repeat pairs and pairs with shared neighbors. GraphSAGE finds positives that the heuristic misses. The remaining ten-seed run will show how consistently those differences hold. Thank you.

## Q&A · About three minutes

- **Why do CN and AA tie at Hits@100?** The hundredth negative score is zero for both on the binary training graph. A positive with at least one common neighbor scores above zero.
- **How do you prevent test-driven tuning?** The runner opens only training and validation files during selection and persists all winners before loading test pairs. The public test results shown during development remain exploratory.
- **Does this isolate the effect of using a GNN?** The comparison measures full systems. GraphSAGE combines text and message passing, and node2vec uses graph structure. The text-only baseline helps interpret the system comparison.
- **Does the weighted check preserve recency?** The dataset retains the original years, and the graph uses them to enforce the cutoff. The weighted heuristic sums counts across the permitted years. Recency-specific weighting is outside this comparison.
- **Why is the seed sweep pending?** The local environment uses CPU for this experiment. The historical CPU GraphSAGE run took roughly 103 seconds per epoch, so tuning and ten fresh seeds require substantially more compute.
