"""The four E. coli benchmark tasks as this folder trains them.

``DATASETS`` maps the short name used for folders and job variables to the task and the
four split families trained (seed 0 of each, the leaderboard splits). The gene-pair task
(Babu 2014) names its families ``*_gene_holdout``: every gene of a validation or test
pair is absent from training, the pair analogue of the single-gene splits. It also has
a fifth family, ``gene_holdout_s0`` (random gene holdout), not in the default list.
"""

from __future__ import annotations

DATASETS: dict[str, dict] = {
    "growth_rate": {
        "task": "ecoli-growth-rate-campos2018",
        "splits": ("random_s0", "seqid30_s0", "seqid50_s0", "position_s0"),
    },
    "morphology": {
        "task": "ecoli-morphology-campos2018",
        "splits": ("random_s0", "seqid30_s0", "seqid50_s0", "position_s0"),
    },
    "gene_interaction": {
        "task": "ecoli-gene-interaction-babu2014",
        "splits": (
            "random_s0",
            "seqid30_gene_holdout_s0",
            "seqid50_gene_holdout_s0",
            "position_gene_holdout_s0",
        ),
    },
    "metabolome": {
        "task": "ecoli-metabolome-fuhrer2017",
        "splits": ("random_s0", "seqid30_s0", "seqid50_s0", "position_s0"),
    },
}
