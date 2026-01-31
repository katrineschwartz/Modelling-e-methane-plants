from os import times
import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd
import ast

#Plot parameters
dataset_colors = ["#60b3c5","#9e66c6",'#5592d7']
grey = '#8a8a8a'
line_width = 3.5

def plot_startups(config_dict,Prices,df,Me):
    # Plot of hydrogen and methane production along with electricity prices and methanation startups
    N_t = len(Prices['pi_e']) # Number of hours in the time horizon
    T = np.array([t for t in range(0, N_t)])

    plt.rcParams.update({
    'font.family': 'Arial',  # monospace font
    'font.size': 25,
    'axes.titlesize': 25,
    'axes.labelsize': 25,
    'xtick.labelsize': 25,
    'ytick.labelsize': 25,
    'legend.fontsize': 25,
    'figure.titlesize': 25
    }) 

    
    fig_1, (ax1, ax2) = plt.subplots(2,1, figsize=(16,8), height_ratios=[1, 0.8])

    fig_1.subplots_adjust(
    top=0.895,
    bottom=0.1,
    left=0.07,
    right=0.99
    )

    m_h_total = df['m_h_u'].sum(axis=1)
    plt.subplots_adjust(hspace=0.08)
    label_methanation_on = False
    label_methanation_startup = False
    wasted_hydrogen = 0
    total_hydrogen = sum(m_h_total)
    print(f'Total hydrogen produced: {total_hydrogen} kg')
    for t in range(N_t):
        for s in range(Me['NS']):
            if df[f'z_SU_{s}'][t] > 0.5:
                ax1.axvline(t-1,linestyle='--',
                                   color=grey,alpha=1,lw=line_width,
                                   label = 'Methanation unit activated' if not label_methanation_on else "")
                label_methanation_on = True
                if s > 0:
                    for i in range(1,Me['D_SU'][s]+1):
                        if df['m_h_su'][t-i] < m_h_total[t-i]:
                            wasted_hydrogen += (m_h_total[t-i]-df['m_h_su'][t-i])
                            ax1.fill_betweenx(y=[df['m_h_su'][t-i],m_h_total[t-i]], x1=t-i-1, x2=t-i,
                                            color='#c35a6b', alpha=0.3, hatch='//', label = 
                                            'Unconverted hydrogen during start-up' if not label_methanation_startup else "")
                        label_methanation_startup = True
    print(f'Total wasted hydrogen during start-ups: {wasted_hydrogen} kg')
    ax1.step(T,m_h_total[:96],color = dataset_colors[0],label='Hydrogen production [kg]',linewidth=line_width)
    ax1.step(T,df['m_m'][:96],color = dataset_colors[1],label='Methane production [kg]',linewidth=line_width)
    ax1.set_xticks(np.arange(0, N_t, step=4))
    ax1.set_xticklabels([])
    ax1.set_ylabel('Production [kg]', color = 'black')
    lines_1, labels_1 = ax1.get_legend_handles_labels()

    #ax2.plot(T, Prices['pi_ch4'][:96], color=dataset_colors[0], label='Methane prices [€/MWh]',linewidth=line_width,linestyle='dotted')
    ax2.set_ylabel('Prices [€/MWh]')
    ax2.plot(T, df['lambda_p'][:96], color=dataset_colors[0], label='Electricity prices [€/MWh]',linewidth=line_width*1.5,linestyle='dotted')
    lines_2, labels_2 = ax2.get_legend_handles_labels()

    lines = lines_1 + lines_2 
    labels = labels_1 + labels_2
    ax1.legend(lines,labels,loc = 'upper center', bbox_to_anchor = (0.5, 1.25), ncol =3, frameon=False,fontsize=20)
    #ax1.set_title('Hydrogen production and prices',pad=24)
    ax2.set_xticks(np.arange(0, N_t, step=4))
    ax2.set_xticklabels(np.arange(0, N_t, step=4)//4)
    ax2.set_xlabel('Time [h]')


    ax1.set_xlim(0, N_t)
    ax2.set_xlim(0, N_t)
    # Major grid:
    ax1.grid(True, which='major', linestyle='-', linewidth=0.75, alpha=0.25)
    # Minor ticks and grid:
    ax1.minorticks_on()
    ax1.grid(True, which='minor', linestyle='-', linewidth=0.25, alpha=0.15)
    ax1.set_axisbelow(True) # <-- Ensure grid is below data
   

    # Major grid:
    ax2.grid(True, which='major', linestyle='-', linewidth=0.75, alpha=0.25)

    # Minor ticks and grid:
    ax2.minorticks_on()
    ax2.grid(True, which='minor', linestyle='-', linewidth=0.25, alpha=0.15)

    ax2.set_axisbelow(True) # <-- Ensure grid is below data
    ax1.spines['right'].set_visible(False)
    ax1.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    plt.show()
    return None

def compare_epsilons(eps_list, scenario):
    # Compare out-of-sample profits for different abiguity radii
    profits_by_epsilon = []
    
    for idx,eps in enumerate(eps_list):
        profits_by_epsilon.append([])
        for fold in range(2, 3):
            sheet = f'DRO_normal_eps{eps}_scen{scenario}_fold{fold}_crt40_'
            df_temp = pd.read_csv(f"methanation_model/Results/{sheet}profits_OOS.csv", sep=';')
            profits_by_epsilon[idx].extend(df_temp.iloc[:,0].values)

    plt.rcParams.update({
    'font.family': 'Arial',  # monospace font
    'font.size': 25,
    'axes.titlesize': 25,
    'axes.labelsize': 25,
    'xtick.labelsize': 25,
    'ytick.labelsize': 25,
    'legend.fontsize': 25,
    'figure.titlesize': 25
    }) 

    fig1, ax1 = plt.subplots(1,1,figsize=(10,6))
    fig1.subplots_adjust(
    top=0.915,
    bottom=0.130,
    left=0.135,
    right=0.980
    )
    ax1.scatter(eps_list, [np.mean(profits) for profits in profits_by_epsilon], marker='o', linestyle='-', color=dataset_colors[2], label='Average Profit')

    ax1.set_xticks(ticks=eps_list)
    ax1.set_xticklabels(eps_list)
    ax1.set_xlim(min(eps_list)-0.01, max(eps_list)+0.01)
    ax1.set_ylabel('Average profit [EUR]')
    
    ax1.grid(True, which='major', linestyle='-', linewidth=0.75, alpha=0.25)
    # Minor ticks and grid:
    ax1.minorticks_on()
    ax1.grid(True, which='minor', linestyle='-', linewidth=0.25, alpha=0.15)
    ax1.set_axisbelow(True) 
    ax1.set_xlabel('Ambiguity radius')
 
    ax1.spines['right'].set_visible(False)
    ax1.spines['top'].set_visible(False)
    ax1.legend(loc = 'upper center', bbox_to_anchor = (0.5, 1.16), ncol =4, frameon=False)   

    plt.show()
    return None

def compare_folds(eps_list, scenario):
    # K-fold cross validation comparison of out-of-sample profits
    profits_by_fold = []
   
    for fold in range(0, 4):
        profits_by_fold.append([])
        for eps in eps_list:
            sheet = f'DRO_eps{eps}_scen{scenario}_fold{fold}_crt40_'
            df_temp = pd.read_csv(f"methanation_model/Results/{sheet}profits_OOS.csv", sep=';')
            profits_by_fold[fold].extend(df_temp.iloc[:,0].values)

    plt.rcParams.update({
    'font.family': 'Arial',  # monospace font
    'font.size': 25,
    'axes.titlesize': 25,
    'axes.labelsize': 25,
    'xtick.labelsize': 25,
    'ytick.labelsize': 25,
    'legend.fontsize': 25,
    'figure.titlesize': 25
    }) 

    fig,ax1 = plt.subplots(1,1,figsize=(10,6))

    fig.subplots_adjust(
    top=0.915,
    bottom=0.080,
    left=0.150,
    right=0.985
    )
    
    meanlineprops = dict(linestyle='-', linewidth=3.5, color=dataset_colors[1],)
    medianlineprops = dict(linestyle='-', linewidth=3.5, color=dataset_colors[0],)
    
    ax1.plot([],[], color=medianlineprops['color'], linewidth=3.5, label='Median Profit')
    ax1.plot([],[], color=meanlineprops['color'], linewidth=3.5, label='Mean Profit')

    bplot = ax1.boxplot(profits_by_fold, tick_labels=[f'Fold {i}' for i in range(4)],medianprops=medianlineprops, meanprops=meanlineprops, meanline=True, showmeans=True, patch_artist=True)

    for patch in bplot['boxes']:
        patch.set_facecolor(grey)
        patch.set_alpha(0.6)

    ax1.legend(['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4'], loc='upper right')
    ax1.set_ylabel('Profit [EUR]')
    ax1.legend(loc = 'upper center', bbox_to_anchor = (0.5, 1.13), ncol =4, frameon=False)    
    ax1.grid(True, which='major', linestyle='-', linewidth=0.75, alpha=0.25)
   
    ax1.set_xticklabels(labels=[f'Fold {i}' for i in range(1,5)], rotation=0)
    ax1.spines['right'].set_visible(False)
    ax1.spines['top'].set_visible(False)
    # Minor ticks and grid:
    ax1.minorticks_on()
    ax1.grid(True, which='minor', linestyle='-', linewidth=0.25, alpha=0.15)
    ax1.set_axisbelow(True)
    
    plt.show()
    return None

def compare_crt(eps, scenario, fold):
    # Compare out-of-sample profits for different certificate prices
    profits = {}
    for crt in range(0,160,10):
        sheet = f'DRO_normal_eps{eps}_scen{scenario}_fold{fold}_crt{crt}_'
        df_temp = pd.read_csv(f"methanation_model/Results/{sheet}profits_OOS.csv", sep=';')
        profits[crt] = df_temp.iloc[:,0].values

    plt.rcParams.update({
    'font.family': 'Arial',  # monospace font
    'font.size': 25,
    'axes.titlesize': 25,
    'axes.labelsize': 25,
    'xtick.labelsize': 20,
    'ytick.labelsize': 25,
    'legend.fontsize': 25,
    'figure.titlesize': 25
    }) 

    fig1, ax1 = plt.subplots(1,1,figsize=(10,6))

    fig1.subplots_adjust(
    top=0.925,
    bottom=0.130,
    left=0.150,
    right=0.985
    )
    ax1.spines['right'].set_visible(False)
    ax1.spines['top'].set_visible(False)
    meanlineprops = dict(linestyle='-', linewidth=3.5, color=dataset_colors[1],)
    medianlineprops = dict(linestyle='-', linewidth=3.5, color=dataset_colors[0],)
    
    ax1.plot([],[], color=medianlineprops['color'], linewidth=3.5, label='Median Profit')
    ax1.plot([],[], color=meanlineprops['color'], linewidth=3.5, label='Mean Profit')

    bplot = ax1.boxplot(profits.values(), labels=profits.keys(), patch_artist=True,meanline =True, meanprops=meanlineprops, medianprops=medianlineprops, showmeans=True)
    for patch in bplot['boxes']:
        patch.set_facecolor(grey)
        patch.set_alpha(0.6)
    
    ax1.set_xticks(ticks=range(1, len(profits)+1))
    ax1.set_xticklabels(labels=profits.keys(), rotation=0)
    ax1.set_xlabel('Certificate price [EUR/MWh]')
    ax1.set_ylabel('Profit [EUR]')
    ax1.legend(loc = 'upper center', bbox_to_anchor = (0.5, 1.13), ncol =4, frameon=False) 
    ax1.grid(True, which='major', linestyle='-', linewidth=0.75, alpha=0.25)
    # Minor ticks and grid:
    ax1.minorticks_on()
    ax1.grid(True, which='minor', linestyle='-', linewidth=0.25, alpha=0.15)
    ax1.set_axisbelow(True)
    ax1.spines['right'].set_visible(False)
    ax1.spines['top'].set_visible(False)
    plt.show()

    return None

def compare_methane_production(eps_list, scenario):
   # Compare out-of-sample methane production for different epsilon values
    profits_by_epsilon = []
    bids_by_epsilon = []
    profits_by_epsilon_normal = []
    bids_by_epsilon_normal = []

    def parse_array(cell):
        if pd.isna(cell):
            return np.nan
        # remove brackets and split on whitespace
        values = cell.strip("[]").split()
        return np.array(values, dtype=float)

    for idx,eps in enumerate(eps_list):
        profits_by_epsilon.append([])
        profits_by_epsilon_normal.append([])
        for fold in range(2, 3):
            sheet = f'DRO_eps{eps}_scen{scenario}_fold{fold}_crt40_'
            df_profit = pd.read_csv(f"methanation_model/Results/{sheet}profits_OOS.csv", sep=';')
            profits_by_epsilon[idx].extend(df_profit.iloc[:,0].values)
            df_bid = pd.read_csv(f"methanation_model/Results/{sheet}bids.csv", sep=';')
            df_bid = df_bid.applymap(parse_array)
            df_bid["epsilon"] = eps
            df_bid = df_bid.set_index("epsilon")
            bids_by_epsilon.append(df_bid)

            sheet_normal = f'DRO_normal_eps{eps}_scen{scenario}_fold{fold}_crt40_'
            df_profit_normal = pd.read_csv(f"methanation_model/Results/{sheet_normal}profits_OOS.csv", sep=';')
            profits_by_epsilon_normal[idx].extend(df_profit_normal.iloc[:,0].values)
            df_bid_normal = pd.read_csv(f"methanation_model/Results/{sheet_normal}bids.csv", sep=';')
            df_bid_normal["epsilon"] = eps
            df_bid_normal = df_bid_normal.set_index("epsilon")
            bids_by_epsilon_normal.append(df_bid_normal.values.flatten().tolist())

    bids_by_epsilon = pd.concat(bids_by_epsilon)
    simulations = pd.read_csv('simulations.csv')

    in_sample_idx = list(range(2*scenario, (2+1)*scenario))
    simulations_OOS = simulations.drop(simulations.columns[in_sample_idx], axis=1).iloc[:,:45]

    from input_data import data_pi_ch4
    pi_ch4_mwh = data_pi_ch4(96) # Price of methane [EUR/MWh]

    NCV_ch4 = 50 # Net calorific value of methane [MJ/kg]
    NCV_ch4_MWh = NCV_ch4/3600 # MJ/kg to MWh/kg

    pi_ch4 = (pi_ch4_mwh+40)*NCV_ch4_MWh # Price of methane [EUR/kg]

    methane_eps = []
    methane_eps_normal = []
    for idx, eps in enumerate(eps_list):
        methane_s = []
        methane_s_normal = []
        for idx_s, s in enumerate(simulations_OOS.columns):
            bid = bids_by_epsilon[s][eps]
            Prices = simulations_OOS[s].values
            methane_s.append((profits_by_epsilon[idx][idx_s]+sum(bid*Prices*(1/4)))/pi_ch4[0])

            bid_normal = bids_by_epsilon_normal[idx]
            methane_s_normal.append((profits_by_epsilon_normal[idx][idx_s]+sum(bid_normal*Prices*(1/4)))/pi_ch4[0])
            if methane_s[-1] <0:
                print(methane_s[-1])
                print("eps", eps, "s", s)
                print(Prices)
                print("profits", profits_by_epsilon[idx][idx_s])
                print("bid*Prices", sum(bid*Prices)) # in kg
        methane_eps.append(methane_s)
        methane_eps_normal.append(methane_s_normal)

    print(methane_eps_normal)
    plt.rcParams.update({
    'font.family': 'Arial',  # monospace font
    'font.size': 25,
    'axes.titlesize': 25,
    'axes.labelsize': 25,
    'xtick.labelsize': 25,
    'ytick.labelsize': 25,
    'legend.fontsize': 25,
    'figure.titlesize': 25
    }) 

    fig1, ax1 = plt.subplots(1,1,figsize=(10,6))
    
    fig1.subplots_adjust(
    top=0.915,
    bottom=0.130,
    left=0.135,
    right=0.980
    )
    
    meanlineprops = dict(linestyle='-', linewidth=3.5, color=dataset_colors[1],)
    medianlineprops = dict(linestyle='-', linewidth=3.5, color=dataset_colors[0],)
    
    ax1.plot([],[], color=medianlineprops['color'], linewidth=3.5, label='Reformulated median')
    ax1.scatter(range(1,len(eps_list)+1), [np.mean(methane) for methane in methane_eps_normal], marker='x',s=80, color='black', label='DRO',zorder=10, linewidths=2.5)
    ax1.plot([],[], color=meanlineprops['color'], linewidth=3.5, label='Reformulated mean')

    bplot = ax1.boxplot(methane_eps, labels=eps_list, patch_artist=True,meanline =True, meanprops=meanlineprops, medianprops=medianlineprops, showmeans=True)
    for patch in bplot['boxes']:
        patch.set_facecolor(grey)
        patch.set_alpha(0.6)
    
    
    ax1.set_xticks(ticks=range(1,len(eps_list)+1))
    ax1.set_xticklabels(eps_list)
    
    ax1.set_ylabel('e-methane [Kg CH4]')
    
    ax1.grid(True, which='major', linestyle='-', linewidth=0.75, alpha=0.25)
    # Minor ticks and grid:
    ax1.minorticks_on()
    ax1.grid(True, which='minor', linestyle='-', linewidth=0.25, alpha=0.15)
    ax1.set_axisbelow(True) 
    ax1.set_xlabel('Ambiguity radius')

    ax1.spines['right'].set_visible(False)
    ax1.spines['top'].set_visible(False)
    ax1.legend(loc = 'upper center', bbox_to_anchor = (0.5, 1.20), ncol =2, frameon=False)   
    
    plt.show()

    return None
    
def in_sample_bidding_curve(eps, time, scenario, fold):
    # Plot the bidding curve for a given epsilon, time, scenario, and fold
    # Construct the filename based on parameters
    filename_reformulated = f'methanation_model/Results/reformulated_eps{eps}_scen{scenario}_fold{fold}_crt40_bidding_curve.csv'
    filename_DRO = f'methanation_model/Results/DRO_eps{eps}_scen{scenario}_fold{fold}_crt40_bidding_curve.csv'
    
    # Read the CSV file
    df_reformulated = pd.read_csv(filename_reformulated, sep=';')
    df_DRO = pd.read_csv(filename_DRO, sep=';')
    
    # Filter data for the specified time period
    df_reformulated_time = df_reformulated[f'{time}']
    df_DRO_time = df_DRO.loc[[time]]
    df_plot = pd.DataFrame(df_reformulated_time.tolist())
    
    df_plot['dict'] = df_plot.iloc[:, 0].apply(ast.literal_eval)
    df_plot = df_plot['dict'].apply(pd.Series)
    # Plot the bidding curves
    plt.figure(figsize=(10, 6))
    plt.rcParams.update({
        'font.family': 'Arial',  # monospace font
        'font.size': 25,
        'axes.titlesize': 25,
        'axes.labelsize': 25,
        'xtick.labelsize': 25,
        'ytick.labelsize': 25,
        'legend.fontsize': 25,
        'figure.titlesize': 25
    }) 
  
    axes = plt.gca()
    axes.spines['top'].set_visible(False)
    axes.spines['right'].set_visible(False)
    plt.scatter(df_plot['p'],df_plot['c_el'], marker='o', color=dataset_colors[1])
    plt.scatter( df_DRO_time['c'], df_DRO_time['lambda_p'], marker='s', color=dataset_colors[2])
    plt.step(sorted(df_plot['p']), [y for y in sorted(df_plot['c_el'], reverse = True)], where='pre', label='Reformulated DRO Bid', color=dataset_colors[1], linewidth=line_width)
    plt.axvline(x=df_DRO_time['c'].values[0], color=dataset_colors[2], linestyle='--', label='DRO Bid', linewidth=line_width)
    plt.legend(loc = 'upper center', bbox_to_anchor = (0.5, 1.15), ncol =2, frameon=False)
    plt.xlim(0, 6.3)
    plt.xlabel('Quantity [MW]')
    plt.ylabel('Price [EUR/MWh]')
    # Major grid
    plt.grid(True, which='major', linestyle='-', linewidth=0.75, alpha=0.25)

    # Minor ticks + grid
    plt.minorticks_on()
    plt.grid(True, which='minor', linestyle='-', linewidth=0.25, alpha=0.15)

    # Grid under data
    plt.gca().set_axisbelow(True)
    plt.show()