# %% Import libraries
import numpy as np
import pandas as pd 
import components, input_data, run_model, results, functions

# %% Define config
config_dict = {
    "price_scenario": 0, #Price scenario for deterministic model [0:200]
    'solver':'gurobi', # choose solver (gurobi)
    'print_model': 0, # control model printing
    'threads': 0, # number of threads for solver (0: use default)
    'model': 'reformulated', # 'deterministic' or 'DRO' or 'reformulated'
    'epsilon':0.1,    #radius of ambiguity set
    'N_scenarios':5, #number of scenarios for stochastic programming
    'N_folds':4, #number of folds for cross-validation, changes to number of folds may require adjustment in results.py
    'fold':2,   #Chosen fold [0:4]
    'crt': 40, # E-methane certificate price [EUR/MWh]
    'D0': 0 # Time off before t=1 [h]
}

# %% Time horizon
N_t=24*4

################# Input system data #################
# Electrolyzer
El_cap_tot = 6.2 # Total electrolyzer capacity  [MW]
N_u = 2 # Number of unit (integer value)
El_cap = El_cap_tot/N_u # Capacity of each elctrolyzer unit [MW]

################# Electrolyzer data #################
El = {'El_cap_tot': El_cap_tot, # Total electrolyzer capacity [MW]
      'El_cap':El_cap, # Electrolyzer unit (i.e., stack) capacity [MW]
      'N_u': N_u, # number of units
      'P_min':0.25, # % minimum load
      'P_sb': 0.01, # % Power consumption in stand-by state
      }

################# Methanation data #################
Me = {'R': 1.989459325, # CH4 to H2 ratio [kg CH4/kg H2]
      'eta_SU': 0.999, # Conversion efficiency during startup (fraction of nominal efficiency)
      'eta_reg': 0.9995, # Conversion efficiency during regular operation (fraction of nominal efficiency)

      ################# Startup parameters #################
      'NS': 3, # Number of startup levels
      'D_SU': [0,1*4,3*4], # Start-up duration [h]
      'T_SU': [0,5*4,12*4,1000], # Time-off required to reach each startup level [h]
      'P_SU': [[],[1/3,1/3,1/3,1/3],[1/6,1/6,1/6,1/6,1/6,1/6,1/6,1/6,1/6,1/6,1/6,1/6]], # Start-up power profile (fractions of nominal power)
    }
Me.update({'M':N_t}) # Big M for unit commitment constraints
 
# Find power corresponding to max. efficiencys
P_eta_max = components.p_eta_max_fun(El) # around 28% of maximum power

# Define piece-wise linear segments for electrolyzer operation
P_segments = [El["P_min"], P_eta_max,  0.4240,	0.5680,	0.7120,	0.8560,  1]

p_val = np.array(P_segments)*El["El_cap"]
El.update({'p_val': p_val})

# Initialize electrolyzer based on the chosen model for the hydrogen production curve
components.initialize_electrolyzer(El,config_dict) # Initialize electrolyzer (approximation coeff., etc.)

H = min([2*(El_cap*El['a'][s]+El['b'][s]) for s in range(El['NL'])])# Maximum hydrogen production capacity [kg/h]
Me.update({'H': H})

pi_ch4_mwh = input_data.data_pi_ch4(N_t) # Price of methane [EUR/MWh]

# Calculate price of methane in EUR/kg
NCV_ch4 = 50 # Net calorific value of methane [MJ/kg]
NCV_ch4_MWh = NCV_ch4/3600 # MJ/kg to MWh/kg

#update gas price data
pi_ch4 = (pi_ch4_mwh+config_dict['crt'])*NCV_ch4_MWh # Price of methane [EUR/kg]

#import simulated electricity price scenarios
simulations = pd.read_csv('simulations.csv') 
simulations = simulations.iloc[:,:config_dict['N_scenarios']*config_dict['N_folds']]
pi_e = simulations.iloc[:, config_dict['price_scenario']].values # Electricity prices [EUR/MWh]
Prices = {'pi_e': pi_e, # Electricity prices [EUR/MWh]
          'N_t':len(pi_e), # Number of hourly timesteps
          'pi_ch4': pi_ch4, # Price of methane [EUR/kg]
          'pi_ch4_MWh': pi_ch4_mwh # Price of methane [EUR/MWh]
          } 


if __name__ == "__main__":

    if config_dict['model'] == 'deterministic':
        obj_val, comp_time, df = run_model.solve_fun(config_dict,El,Me,Prices)
        results.plot_startups(config_dict,Prices,df,Me)
    else:

        if config_dict['model'] == 'reformulated':    
            Prices.update({'pi_e':simulations.iloc[:, :config_dict['N_scenarios']].values.T}) # Update prices with in-sample simulated prices
            obj_val, comp_time, df = run_model.solve_fun(config_dict,El,Me,Prices)

        elif config_dict['model'] == 'DRO':
            Prices.update({'pi_e':simulations.iloc[:, :config_dict['N_scenarios']].values.T}) # Update prices with in-sample simulated prices
            obj_val, comp_time, df = run_model.solve_fun(config_dict,El,Me,Prices)


        # Out-of-sample evaluation
        in_sample_idx = list(range(config_dict['N_scenarios']*config_dict['fold'], config_dict['N_scenarios']*(config_dict['fold']+1)))
        simulations_OOS = simulations.drop(simulations.columns[in_sample_idx], axis=1)

        if config_dict['model'] == 'reformulated':
            bidding_curve = functions.make_bidding_curve(config_dict,df)
            bids = functions.out_of_sample_bids(bidding_curve,simulations)
        elif config_dict['model'] == 'DRO':
            bids = df['c']
            bidding_curve = pd.concat([df['lambda_p'], df['c']], axis=1)

        m = run_model.model_OSS_template(config_dict,El,Me,Prices,p_fixed=None)
        profit_OOS = []
        for col in simulations_OOS.columns:
            obj_val_scenario = 0
            Prices.update({'pi_e': simulations_OOS[col].values})# Update prices with out-of-sample simulated prices
            if config_dict['model'] == 'reformulated':
                p_fixed = bids[col]['p_bought']
            elif config_dict['model'] == 'DRO':
                p_fixed = bids
            obj_val_scenario, comp_time_scenario, df_scenario = run_model.solve_OSS(m,config_dict,El,Me,Prices,p_fixed)
            profit_OOS.append(obj_val_scenario)


        File_name= f"methanation_model/Results/{config_dict['model']}_eps{config_dict['epsilon']}_scen{config_dict['N_scenarios']}_fold{config_dict['fold']}_crt{config_dict['crt']}_"

        pd.DataFrame(bids).to_csv(File_name + "bids.csv", index=False,sep=';')
        pd.DataFrame(profit_OOS,columns=["OOS Profit"]).to_csv(File_name + "profits_OOS.csv", index=False,sep=';')
        pd.DataFrame(bidding_curve).to_csv(File_name+"bidding_curve.csv", index=False,sep=';')
        pd.DataFrame([comp_time],columns=["Computation Time"]).to_csv(File_name+"comp_time.csv", index=False,sep=';')
    

def OOS_plotting(scenario, fold, eps):
    #Plots the production schedule for a given OSS realisation, fold, and epsilon

    # Import bids for the corresponding scenario, fold, and epsilon
    File_name = f"methanation_model/Results/DRO_eps{eps}_scen{scenario}_fold{fold}_crt{config_dict['crt']}_bids.csv"
    bids = pd.read_csv(File_name,delimiter=';')
    
    # Read out-of-sample simulations
    simulations = pd.read_csv('simulations.csv')
    s = bids[scenario][0]
    bid_arr = np.fromstring(s.strip("[]"), sep=" ")
    # Setup model template
    m = run_model.model_OSS_template(config_dict, El, Me, Prices, p_fixed=None)
    
    # Run OOS for the scenario
    Prices.update({'pi_e': simulations[scenario].values})
    p_fixed = bid_arr

    obj_val_scenario, comp_time_scenario, df = run_model.solve_OSS(m, config_dict, El, Me, Prices, p_fixed)
    df.to_clipboard(excel=True)
    results.plot_startups(config_dict, Prices, df, Me)
    
    return None
