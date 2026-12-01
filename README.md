# Automated Patch Correctness Assessment in the Era of Large Language Models

This is the repository for reproducing the experiments of the paper *Automated Patch Correctness Assessment in the Era of Large Language Models*.

## Structure

```
APCA_in_the_era_of_LLMs/
├── analyze/                      # scripts for analyzing patch features
│   ├── feature_collection/       # saved patch features
│   ├── cli.py                    # entry of the analyzing framework
│   └── ......
├── baselines/                    # code for reproducing studied APCA methods
│   ├── RunBaseline.py            # entry for the reproduction framework
│   └── ......
├── datasets/                     # used and collected datasets
├── reference_scripts/            # reference shell scripts for reproducing
├── util/                         # auxiliary utilities
├── JavaFileExtractor.jar         # a package helping analyzing Java files
├── README.md
├── requirements_1.txt            # dependency requirements for some APCA methods
├── requirements_2.txt            # dependency requirements for some APCA methods
└── requirements_3.txt            # dependency requirements for some APCA methods
```

## Dependency
Because there are conflicts among different APCA methods, we recommend to create three separate virtual environments.

For Tian20, ODS, CACHE, PANTHER, RLSA, and APPT, please refer to `requirements_1.txt`; For Quatrain and Qamhaen, please refer to `requirements_2.txt`; For LLM4PatchCorrect and Peft, please refer to `requirements_3.txt`.

## Reproduction
### RQ1
To reproduce the results of the 10 APCA methods in RQ1, please go to the `baselines` directory, then execute `RunBaseline.py` along with necessary parameters.

To reproduce the result of Tian20 under 10-fold cross validation on CACHE-small (Lin2022TOSEM), for example, run the following command:

```shell
python RunBaseline.py \
   --baseline Tian20 \
   --save_target_root path/to/save/trained/models/and/evaluation/results \
   --working_mode train \
   --division_mode fold \
   --dataset Lin2022TOSEM \
   --model_path path/to/the/pretrained/BERT/model
```

Notably, different APCA methods require setting different parameters. Please see the comments of `RunBaseline.py` from line 51 to 84 and set the parameters accordingly. You can also refer to the shell scripts under `reference_scripts`. The scripts that start with "train" are the corresponding scripts for RQ1.

### RQ2
To reproduce the results in RQ2, please ensure that the target APCA methods have been trained (if necessary). After that, please go to the `baselines` directory, then execute `RunBaseline.py` along with necessary parameters.

Taking reproducing the result of Tian20 under 10-fold cross validation as an example, run the following command:

```shell
python RunBaseline.py \
   --baseline Tian20 \
   --save_target_root root/to/save/trained/models/and/evaluation/results \
   --working_mode test \
   --division_mode fold \
   --dataset Lin2022TOSEM \
   --model_path path/to/the/pretrained/BERT/model \
   --test_dataset_path ../datasets/LLMPatch_all_patches.pkl
```

You can refer to the scripts that start with "test" under `reference_scripts` when reproducing each method.

For RQ2 Peft, keep `--dataset Lin2022TOSEM` and explicitly set
`--test_dataset_path ../datasets/LLMPatch_all_patches.pkl` as in the RQ2
example. The runner retrieves labeled examples from CACHE-small, allowing
same-defect examples in fold mode and excluding them in group mode.

### RQ3 and Discussion feature comparisons

Train and evaluate the methods on Merge under both division modes, using
`--dataset Merge` and `--save_detailed_result`. Run `RunBaseline.py` from
`baselines/` as above. For LLM4PatchCorrect, use the respective Merge offline
retrieval file: `offline_similar_patches_merge_allow_same_defect.json` for
fold and `offline_similar_patches_merge.json` for group. Pass the corresponding
`--division_mode` so the results are saved under the correct protocol.

Run the analysis from the repository root. Install its dependencies in the
analysis environment with `python -m pip install -r requirements_analysis.txt`.
To read prediction files directly from the baseline output, set `--results-root`
to the directory supplied to `--save_target_root`:

```shell
python -m analyze.rq3 --results-root result --results-layout baseline --output reports/rq3
```

The baseline layout uses
`METHOD/output/train_on_Merge/{fold,group}/N/eval_result/eval_result.xlsx` for
the ten held-out partitions. LLM4PatchCorrect has one workbook per protocol
at `METHOD/output/train_on_Merge/{fold,group}/eval_result.xlsx`. For existing
per-method consolidated workbooks, use `--results-layout merge_xl` and point
`--results-root` to the directory containing
`METHOD/METHOD_10_{fold,group}.xlsx`. Both layouts expect the first three
columns to be patch path, true label, and prediction. Missing and invalid
labels or predictions are excluded and reported.

The default run analyzes all ten methods, both protocols, and all three
feature dimensions. It writes the following CSV files:

- `single.csv` contains eligible feature-versus-complement comparisons. It
  reports both groups' errors and sizes, their AERs, RD, the defect-clustered
  CR1 confidence interval and two-sided p-value, and the BH-adjusted q-value.
  BH is applied within each method and protocol across the tested features.
  The RD threshold determines the direction label and q supplies additional
  statistical evidence. Rates and differences are written as fractions.
- `summary.csv` reports valid predictions, overall AER, numbers of eligible
  and tested features, and counts meeting the RD and RD-plus-BH criteria.
- `pairs.csv` implements the first question in Section 6.2. Each constituent
  feature must be eligible, have AER at most 0.40, and fall below the positive
  RD threshold. A hit requires a joint AER above 0.50 and joint RD at least
  0.05 versus the remaining patches with known status for both features.
- `conditional.csv` implements the second question in Section 6.2. It reports
  within-feature comparisons for each method affected by a weakness shared
  by a majority of the selected methods. Select all ten to reproduce the
  paper's majority rule.
- `categories.csv` reports the counts for the representation groups from
  Section 6.3 on each method's valid predictions and on the common set.
- `direct.csv` reports any requested direct comparisons between two feature
  groups. Join mutually exclusive features with commas to pool their bins.
  Pair, conditional, category, and direct comparisons are descriptive.

Use `--methods`, `--protocol`, and `--analysis` to choose the scope.
`--select-feature` filters the output after computing BH, so the selected
features retain their full-family q-values. Supplying `--features` instead
changes the input dimensions and can change the BH families. Run
`python -m analyze.rq3 --help` for thresholds and other options.

```shell
python -m analyze.rq3 --results-root result/merge_cross_validation --protocol group --methods Tian20 ODS --analysis single --select-feature modSimVLow --compare 'logicPureAdd<=5' 'logicPureAdd>10' --output reports/selected
```
