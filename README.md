# Modelling-e-methane-plants

This project aims to model the dynamic start-up of a biomethanation unit together with the operation of the hydrogen suppling electrolyser

It includes code for 4 different optimisation models
* Deterministic model
* DRO model
* Reformulated DRO model
* OOS model

OOS model is only relevant to analyse the bidding strategies from the DRO and reformulated model.
Deterministic model is used to validate the modelling of the PtG plant

The models are run upon price scenarios and gas price data.

The electrolyser modelling is based on a framework crated by Raheli et al. (2023) DOI: https://doi.org/10.1016/j.compchemeng.2023.108450 

# Running the models
The models can be run in main.py 

Here the different confirguration settings can be changes accordingly
* Number of scenarios
* Chosen fold
* Certificate price
* Model type (DRO, reformulated, deterministic)
* Ambiguity radius
* D0 -> Duration of downtime prior to t=0

# Displaying results
The project also includes simple result visualizations, which can be found in results.py, and can be run using main_results.py aslong as the required result files are created.
