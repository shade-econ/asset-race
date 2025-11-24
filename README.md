# The Race Between Asset Supply and Asset Demand

This repository replicates the figures and tables in "[The Race Between Asset Supply and Asset Demand](https://shade-econ.github.io/jh_assetrace.pdf)", by Adrien Auclert, Hannes Malmberg, Matthew Rognlie, and Ludwig Straub, prepared for the 2025 Jackson Hole conference.

The code requires standard numerical Python packages (`numpy`, `scipy`, `matplotlib`, `pandas`, `statsmodels`) and Jupyter notebooks. We have tested it using Python 3.12+. 

If you run into any difficulties with the code, please feel free to post on the repository's issue tracker.

## Organization

#### Notebooks

The main results in the paper are obtained in three Jupyter notebooks:

- `main.ipynb` follows the main narrative of the paper and produces most of its figures and tables, including all from sections 2, 4, 5, and 6.
- `sec3.ipynb` produces figures that depict shift shares and life-cycle profiles, including all figures in section 3, and also figures B.1, C.1, E.2, and F.1 in the appendix.
- `extra.ipynb` produces figures D.1, E.1, and E.3 in the appendix.


#### Supporting code
There are also several supporting modules and subfolders:

- `asset_demand.py` calculates asset demand shifters (demographics, inequality, productivity, social security) as well as the asset demand semielasticity.
- `asset_supply.py` calculates the components of asset supply, decompositions of asset supply, and the asset supply semielasticity.
- `fiscal.py` calculates the fiscal projections and "fiscal race" used in section 5, and also the long-run equilibrium exercises for 5 and 6.
- `life_cycle.py` provides the underlying sufficient-statistic formulas for asset demand, and also has generic code for the core life-cycle model.
- `utilities.py` has a few utility functions used in other modules.
- `data/` has the data files and pipeline (see below).
- `figures/` is where figures and tables are saved after being produced.
- `plotting/` has supporting functions to build figures (customizing appearance, labels, etc.).
- `tests/` has some test code, which can be invoked by running `pytest` in the main directory, assuming `pytest` is installed. The most nontrivial tests are those in `tests/test_life_cycle.py`, which numerically validate many of the results in section 3.

## Data pipeline

The data used by the notebooks and modules above is contained in the `data/` folder, and is loaded by the rest of the code via the `data/load_data.py` module.

This data is derived from a number of sources, which we group into three categories, corresponding to subfolders in `data/`:
- `raw_data/` has "raw" data directly from original sources that we distribute as part of the repository.
- `downloaded_data/` has data that we have compiled from FRED and the UN World Population Prospects (the latter's source files being too large for us to redistribute directly). This data can be redownloaded and rebuilt by running `rebuild.rebuild_downloaded_data()`.
- `intermediate_data/` has intermediate data that we produced from microdata—including the SCF, PSID, and DINA—following the procedures described in appendices B and D. This includes the profiles of wealth, income, consumption, and entitlements by age, which are in `profiles.csv`, and also the shifts in asset demand implied by changing inequality. Please contact us if you would like access to the code underlying this part.

Some processing on this data is done by `rebuild.rebuild_final_data()`, which combines aggregate data and profiles to produce the `final_data/` folder. Note that both `rebuild` functions are included as an option at the top of `main.ipynb`.

## Notes
The three notebooks produce all figures, tables, and numbers cited in the paper, except for figures D.2 and D.3 in the appendix, and figure 22 in section 7. Figures D.2 and D.3 are produced in a separate microdata pipeline, mentioned above, that processes the PSID. Figure 22 is produced by code that is not yet integrated in this repository, but will be soon—stay tuned!

Finally, we are indebted to the outstanding research assistance provided by Seyed Hosseini, Tyan Lee, and Santiago Medina.
