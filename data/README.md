# Data

`cookie_cats.csv` is the public **Cookie Cats** A/B test dataset (90,189 players of the mobile
puzzle game *Cookie Cats* by Tactile Games, originally published for the DataCamp project
"Mobile Games A/B Testing with Cookie Cats" and widely mirrored, e.g. on Kaggle).

When players reach a "gate" in the game they must wait or pay to continue. The experiment moved
the first gate from level 30 (`gate_30`, control) to level 40 (`gate_40`, treatment).

| column | meaning |
|---|---|
| `userid` | unique player id |
| `version` | experiment arm: `gate_30` (control) or `gate_40` (treatment) |
| `sum_gamerounds` | rounds played in the first 14 days after install |
| `retention_1` | player came back 1 day after install |
| `retention_7` | player came back 7 days after install |

The copy in this repo was downloaded from a public GitHub mirror of the dataset. I have not
modified it.
