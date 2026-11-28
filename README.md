# Laser-induced graphene line yield and inverse design

These programs reproduce the scaling laws, allocation of replicate prints, and inverse-design comparisons in *Scaling laws and yield-aware inverse design of laser-induced graphene lines*. They use the five-sheet experimental workbook published by Maxim Polomoshnov and Nitheesh Mukundan Nair at Karlsruhe Institute of Technology. [Original data, version 1](https://doi.org/10.35097/rr0ja48j7cqjud5b).

## Run the analysis

Use Python 3.12 or a compatible version. From the repository root, run `python -m pip install -r requirements.txt`. Download the original workbook from KIT and place it at `datasets/Datasets.xlsx`.

```sh
python analysis/scripts/00_load_clean.py
python analysis/scripts/08_followup_tests.py laws budget
python analysis/scripts/04_inverse_design.py
python analysis/scripts/09_candidate_sets.py
python analysis/scripts/10_paired_intervals.py
```

The first command reads 500 training lines in 100 five-line blocks as well as the original validation, demonstrator, rectangle and model-only worksheets. Outputs are written under `analysis/data` and `analysis/results`. `common.py` defines grouping and repeated folds. `models.py` fits the conductivity window and the joint distribution of resistance and width in a new block. The inverse-design programs work with all measured lines at a selected setting and weight targets equally. The grouped fits compare settings on the original apparatus.

`fixed_exponent_laws.csv` reports the one-constant resistance and width laws. `pool_target_sensitivity.csv` contains 3,096 target–strategy records over two candidate pools and three tolerance pairs. `paired_target_intervals.csv` summarises the 86-target comparison. At ±30% resistance and ±20% width, the expected rounded hit fractions for probability ranking, matching conditional medians and the refitted inverse network are 0.536, 0.498 and 0.305. Excluding each target’s source setting gives 0.350, 0.359 and 0.214.
