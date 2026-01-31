import pandas as pd
import numpy as np

def make_bidding_curve(config_dict,df):
    #Create bidding curve dictionary from DRO results dataframe
    bidding_dict = {}
    for t in range(96):
        p_el = [df[f'c_ts{s}'][t] for s in range(config_dict['N_scenarios'])]
        c_el = [df[f'c_el_ts{s}'][t] for s in range(config_dict['N_scenarios'])] 
        df_temp = pd.DataFrame((c_el,p_el)).T
        df_temp.columns = ['c_el','p']
        df_sorted = df_temp.sort_values(by='c_el')
        bidding_dict[t] = df_sorted.to_dict(orient='records')

    return bidding_dict

def out_of_sample_bids(bidding_dict,simulations):
    #Create out-of-sample bids based on bidding curve and simulated prices
    bids = {}

    # determine time horizon from bidding_dict keys
    T = sorted(bidding_dict.keys())
    N_t = len(T)

    for key, name in enumerate(simulations):
        prices_arr = np.asarray(simulations[name])
        times = T

        p_bought = np.zeros(len(times))

        for t in times:
            forcast_price = prices_arr[t]
            df = pd.DataFrame.from_dict(data=bidding_dict[t])

            # Sort curve for price >= forcast price
            above = df[df['c_el'] >= forcast_price]
            if len(above) > 0:
                #Takes smallets above the forcast price
                index = np.argmin(above['c_el'])
                value = above.iloc[index]['p']
            else:
                value = df['p'].min()
            
            if value > -1e-4 and value < 1e-4:
                value = 0.062 #Min bid to avoid zero bids

            p_bought[t] = value
        bids[name] = {
            'p_bought': p_bought,
        }
    
    return bids