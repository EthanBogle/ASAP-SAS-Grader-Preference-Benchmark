Information about some of the raw data files:
* Train prompts with grades: `train_rel_2.tsv`
* Public test prompts (no grades): `public_leaderboard_rel_2.tsv`
* Public test grades (no prompts): `public_leaderboard_solution.csv`
* Private test prompts (no grades): `private_leaderboard.tsv`
* Private test grades (no prompts): `test.csv`
* `length_benchmark.csv`: Benchmark that classifies results with a random forest regressor on either character or word count. Results are provided for the public test set only.
* `bag_or_words_benchmark.csv`: Benchmark that classifies results using a random forest regressor over unigrams/bigrams. Results are provided for the public test set only.

Every student response is assigned a unique id. For example, for essay prompt 1, the training set is ids 1 to 1672, the public test set is ids 1673 to 2229, and the private test set is ids 2230 to 2787, with the train set for essay prompt 2 starting at 2788.

The columns in each are as follows:
* `train_rel_2.tsv`: Id, EssaySet, Score1, Score2, EssayTest.
* `public_leaderboard_rel_2.tsv`: Id, EssaySet, and EssayText
* `public_leaderboard_solution.csv`: id, essay_set, essay_score, and Usage
* `private_leaderboard.tsv`: Id, EssaySet, and EssayText
* `test.csv`: id, essay_set, essay_weight