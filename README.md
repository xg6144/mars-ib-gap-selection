# MaRs-IB gap selection analysis

For each of 64 matrix templates and two distractor conditions, which pair of three variants has the largest absolute difference in published difficulty coefficient β? This repository reproduces the comparison between design metadata alone and design metadata with frozen ResNet-18 features. It fits the prediction models with each template held out in turn. It does not estimate new item parameters or train the encoder.

## Run on CPU

Tested on Linux with CPython 3.13.13. Use a fresh environment and run these commands from the repository root. The first run downloads about 57 MiB of inputs. It requires network access to GitHub, OSF and the PyTorch model host.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple -r requirements.txt \
    'torch==2.11.0+cpu' 'torchvision==0.26.0+cpu'
python -m unittest discover -s tests -v
python run.py
```

The five tests work offline. The full run verifies input hashes, fits the models, scores the decisions and checks the main counts and intervals. It writes downloaded files to `cache/` and derived files to `results/`. A rerun reuses cached inputs and replaces generated outputs. Use separate directories for inputs and results, since both contain a file called `features.csv`.

| Command or option | Purpose |
|---|---|
| `python run.py --check-only` | Check the existing results without downloading or fitting anything. |
| `--cache PATH --out PATH` | Choose input and output directories. |
| `--early-csv PATH` | Use an existing copy of the OSF item summary. The digest must match. |
| `--device cuda` | Use CUDA with a compatible GPU and CUDA builds of PyTorch and TorchVision. |
| `--pdf --browser PATH` | Also typeset the supplementary PDF with Pandoc and a Chromium executable. |

Install Liberation Serif to match the figure typeface. To select particular regular and bold font files, set both `MARS_FONT_REGULAR` and `MARS_FONT_BOLD` to their paths. Rendering can vary with fonts and software versions.

## Read the outputs

- `results/scores.csv` and `scores_paired.csv` report hit credit and missed gap. Filter on `scenario=primary` and `head=abs_signed`. Design alone selected the largest gap in 52 of 128 triplets. Adding image features gave 46. The paired change was −4.6875 percentage points (95% interval −10.15625 to −0.78125). Mean missed gap increased by 0.04346 β units.
- The intervals resample all 64 templates with replacement 10,000 times, keeping both distractor conditions together and holding fitted predictions and published coefficients fixed. Pilot results were known before the analysis plan was recorded. The model comparisons and sensitivity analyses are retrospective.
- `results/diagnostics/selection_audit.csv` records the 16 changed choices. `historical_metrics.csv` in the results root reports a different outcome, directional agreement with earlier aggregate accuracy. Of 89 eligible pairs, design, design plus images and the human M2 calibration received 50, 53 and 65 correct directions, respectively.
- `results/tables/`, `results/figures/` and `results/supplement/Supplement.md` contain the four main tables, two figures and supplementary tables. The two scripts in `pilot/` document preliminary checks and are independent of the main run.

The accompanying article archive contains frozen predictions and offline scoring instructions. To compare a new run against the extracted archive, substitute its root in the command below. This checks the input manifest, pairs and decisions by key and reports floating-point differences. CPU and GPU predictions can differ slightly even when their chosen pairs and missed gaps agree.

```bash
python analysis/compare_refit.py \
    --reference /path/to/extracted-archive/refine-logs/figure-difficulty-run \
    --refit results --cache cache
```

## Inputs and licensing

The [MIT License](LICENSE) covers the original software in this repository. Third-party stimuli, item tables, pretrained weights and dependency packages retain their own terms. The repository distributes no source data, participant records or model weights.

- Chierchia et al. provide the [MaRs-IB project](https://osf.io/g96f4/) and [2019 aggregate item table](https://osf.io/download/v6hrb/). The [original stimulus collection terms](https://osf.io/download/gkvy4/) specify CC BY-NC 3.0.
- The calibration inputs come from the Daw Lab [item tables and model summaries](https://github.com/ndawlab/mars-irt/tree/04eecdaf77d0ee657c65351eab5ed9e744b1ce14) and [stimulus and presentation files](https://github.com/ndawlab/mars-irt/tree/2ba65518b018191ac8196e8e5754a1bffafaf85e/app/static).
- TorchVision supplies [ResNet-18 ImageNet-1K V1 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth). Input hashes and URLs are recorded in `results/inputs_qa.json` and `results/historical.json`.

See [CITATION.cff](CITATION.cff) for software citation metadata. Include the exact Git commit when reporting a replication.
