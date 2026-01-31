import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from matplotlib import rcParams


## Import time series dataset

# Read CSV file

data_gas = pd.read_csv('./methanation_model/data/ETF_NGP_45_Days.csv', sep=';')

data_gas["Date"] = pd.to_datetime(data_gas["Datetime"], format="%d/%m/%Y", errors="coerce")
mask = data_gas.Date.isnull()
data_gas.loc[mask, 'Date']= pd.to_datetime(data_gas[mask]['Datetime'], format='%d-%m-%Y',errors='coerce')

data_gas_expanded = data_gas.loc[data_gas.index.repeat(24)].copy()
data_gas_expanded['Hour'] = list(np.tile(np.arange(0,24), len(data_gas)))
data_gas_expanded['Date'] = pd.to_datetime(data_gas_expanded['Date']) + pd.to_timedelta(data_gas_expanded['Hour'].astype(int), unit='h')
data_gas_expanded.reset_index(drop=True, inplace=True)
data_gas_expanded.set_index('Date', inplace = True)

def data_pi_ch4(N_t):
    arr = data_gas_expanded[['Gas Price (EUR/MWh)']].to_numpy().flatten()
    arr = arr.astype('float64')
    arr = arr[:N_t]
    return arr
