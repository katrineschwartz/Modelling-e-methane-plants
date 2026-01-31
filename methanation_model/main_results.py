import results
eps = 0.1
scenarios = 5
fold = 0 
results.in_sample_bidding_curve(eps = eps,time = 46,scenario = scenarios,fold=fold)
#results.compare_crt(eps = eps, scenario = scenarios, fold = fold)
#results.compare_epsilons(eps_list = [0.1,0.5,0.9], scenario = scenarios)
#results.compare_methane_production(eps_list = [0.1,0.5,0.9], scenario = scenarios)
#results.compare_folds(eps_list= [0.1,0.5,0.9], scenario = scenarios)