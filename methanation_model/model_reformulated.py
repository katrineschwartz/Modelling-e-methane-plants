import pyomo.environ as pyo
from pyomo.common.timing import TicTocTimer
import numpy as np
import pandas as pd

################# Model for linear relaxation of the hydrogen production (HYP-L)#################
def model_reformulated(config_dict,El,Me,Prices):

    solver = config_dict['solver'] # Choose solver
    
    timer = TicTocTimer()
    timer.tic() # Start timer
    m = pyo.ConcreteModel() # Initialize optimization model
    
    #%%  Define sets

    T = np.array([t for t in range(0, Prices['N_t'])]) # Sets with timesteps
    T_delta = np.array([t for t in range(0, Prices['N_t']+max(Me['D_SU'])+1)]) # Sets with timesteps + extra
    L = np.array([l for l in range(0, El['NL'])]) # Sets with linearization segments
    S = np.array([s for s in range(0, Me['NS'])]) # Sets with startup levels
    m.T = pyo.Set(initialize=T) # Set with timesteps
    m.T_delta = pyo.Set(initialize= T_delta)
    m.L = pyo.Set(initialize=L) # Set with linearization segments
    m.S = pyo.Set(initialize= S) # Set with start-up power profile
    m.omega = pyo.Set(initialize=range(config_dict['N_scenarios']))
    
    U = np.array([m for m in range(0, El['N_u'])]) # Sets with electrolyzer units
    m.U = pyo.Set(initialize=U)
    

    m.omega_pairs = pyo.Set(initialize=[(i, ip) 
                                for i in m.omega 
                                for ip in m.omega 
                                if i < ip])

    # Define Parameters
    m.lambda_m = pyo.Param(m.T, initialize=Prices['pi_ch4'])

    init_dict = {(t, s): Prices['pi_e'][s, t] 
             for s in range(Prices['pi_e'].shape[0]) 
             for t in range(Prices['pi_e'].shape[1])}

    m.lambda_p = pyo.Param(m.T*m.omega, initialize=init_dict)
    m.H = pyo.Param(initialize=Me['H']) # Maximum hydrogen convertable to methane production [kg/h]
    m.M = pyo.Param(initialize=Me['M']) # Big M for unit commitment constraints
    m.P_el_min = pyo.Param(initialize=El['P_min']*El['El_cap']) # Minimum power input electrolyzer [MW]
    m.P_el_max = pyo.Param(initialize=El['El_cap']) # Maximum power input electrolyzer [MW]
    m.P_tot = pyo.Param(initialize=El['El_cap_tot']) # Total electrolyzer capacity [MW]
    m.R = pyo.Param(initialize=Me['R']) # CH4 to H2 ratio [kg CH4/kg H2]
    m.N = pyo.Param(initialize=config_dict['N']) # Conversion between hours and 15-min intervals
    m.eta_SU = pyo.Param(initialize=Me['eta_SU'])
    m.eta_reg = pyo.Param(initialize=Me['eta_reg'])
    m.A = pyo.Param(m.L, initialize={l: El['a'][l] for l in range(El['NL'])}) # Slope of linearization segments
    m.B = pyo.Param(m.L, initialize={l: El['b'][l] for l in range(El['NL'])}) # Intercept of linearization segments
    m.D_SU = pyo.Param(m.S, initialize={s: Me['D_SU'][s] for s in m.S}) # Start-up duration [h]
    m.SI_SU = pyo.Set( dimen=2, initialize=lambda m: ((s, i) for s in m.S for i in range(1, int(m.D_SU[s]) + 1)))
    m.phi_SU = pyo.Param(m.SI_SU, initialize=lambda m, s, i: Me['P_SU'][s][i-1]) # Start-up power profile (fractions of nominal power)
    m.D_DT = pyo.Param(m.S, initialize={s: Me['T_SU'][s+1] for s in m.S}) # Time-off required to reach each startup level [h]
    m.D_0 = pyo.Param(initialize=Me['D0']) # Time off before t=1 [h]
    m.Nr_i = pyo.Param(initialize=config_dict['N_scenarios']) # Number of scenarios    
    m.P_sb = pyo.Param(initialize=El['P_sb']*El['El_cap']) # Stand-by power electrolyzer [MW]
    #%% Define the optimization variables
    
    # Optimization variables for the system
    m.c = pyo.Var(m.T*m.omega, bounds = (0, m.P_tot)) # power bought from the grid in hour t [MW] 

    # Optimization variables for the electrolyzer units
    m.c_el = pyo.Var(m.T*m.U*m.omega, bounds = (0, m.P_el_max)) # power input in the electrolyzer unit u in hour t [MW]
    m.m_h_u = pyo.Var(m.T*m.U*m.omega, bounds = (0, None)) # hydorgen produced in the electrolyzer unit u in hour t  [kg/h]
    m.m_h = pyo.Var(m.T*m.omega, bounds = (0, None)) # Hydrogen for methanation [kg/h]
    m.m_h_su = pyo.Var(m.T*m.omega, bounds = (0, None)) # Hydrogen for methanation start-up [kg/h]
    m.m_m = pyo.Var(m.T*m.omega, bounds = (0, None)) # methane produced in the methanation unit u in hour t  [kg/h]
    m.z_el = pyo.Var(m.T*m.U*m.omega, bounds=(0,1), domain=pyo.Binary) # variable for electrolyzer on/off status

    m.z_m = pyo.Var(m.T*m.omega, bounds=(0, None), domain=pyo.Binary) # variable for methane production
    m.y_SU = pyo.Var(m.T*m.omega, bounds=(0, 1)) # variable for methane Start up
    m.y_SD = pyo.Var(m.T*m.omega, bounds=(0, 1)) # variable for methane Shut down
   
    m.h = pyo.Var(m.T*m.omega, bounds=(0, None)) # variable for methane in start up phase
    m.o_SU = pyo.Var(m.T*m.omega, bounds=(0, None)) # variable for methane in shut down phase
    m.z_SU = pyo.Var(m.T_delta*m.S*m.omega, bounds=(0, 1),domain = pyo.Binary) # variable for methane Start up type
    m.o_h = pyo.Var(m.T*m.omega, bounds=(0, None)) # Auxiliary variable for methane production (McCormick envelope)
    
    #Auxiliary variables for DRO
    epsilon = config_dict['epsilon'] # radius of ambiguity set
    m.k = pyo.Var(bounds=(None, None)) # auxiliary variable for DRO
    m.b = pyo.Var(m.omega, bounds=(None, None)) # auxiliary variable for DRO
    m.a = pyo.Var(m.T*m.omega, bounds=(0, None)) # auxiliary variable for DRO
    m.r = pyo.Var(m.omega, bounds=(None, None)) # auxiliary variable for DRO


    m.obj_val = pyo.Objective(expr = sum(sum(-m.m_m[t,i]*m.lambda_m[t] for i in m.omega) 
                                         for t in m.T)/m.Nr_i + m.k*epsilon + 1/m.Nr_i * 
                                         sum(m.b[i] for i in m.omega), sense=pyo.minimize)
    
    #Constraints for DRO
    def cst_dro_1(m,i):
        return sum(m.c[t,i] * m.lambda_p[t,i] * m.N + m.a[t,i] * (4000 - m.lambda_p[t,i])*m.N 
                   for t in m.T) <= m.b[i]
    m.cst_dro_1 = pyo.Constraint(m.omega, rule=cst_dro_1)

    def cst_dro_2(m,i):
        return  m.r[i] <= m.k
    m.cst_dro_2 = pyo.Constraint(m.omega, rule=cst_dro_2)

    def cst_dro_3(m,t,i):
        return m.a[t,i] >= 0
    m.cst_dro_3 = pyo.Constraint(m.T, m.omega, rule=cst_dro_3)

    def cst_norm_1(m,i):
        return sum(m.a[t,i] - m.c[t,i] for t in m.T) <= m.r[i]
    m.cst_norm_1 = pyo.Constraint(m.omega, rule=cst_norm_1)

    def cst_norm_2(m,i):
        return sum(m.a[t,i] - m.c[t,i] for t in m.T) >= -m.r[i]
    m.cst_norm_2 = pyo.Constraint(m.omega, rule=cst_norm_2)

    
    #Non-increasing curve contraint
    def cst_non_increase(m,t,i,ip):
        return (m.lambda_p[t,i] - m.lambda_p[t,ip])*(m.c[t,i]-m.c[t,ip])  <=0
    m.constraint_non_increase_curve = pyo.Constraint(m.T, m.omega_pairs, rule = cst_non_increase)

    #%%  Define optimization constraints

    def cst_bal(m, t, i):
        return (m.c[t,i] - sum(m.c_el[t,u,i] for u in m.U) 
                -sum((1-m.z_el[t,u,i])*m.P_sb for u in m.U) == 0)
    m.cst_bal = pyo.Constraint(m.T,m.omega, rule=cst_bal)

    ############# Eletrolyzer constraints ##################
    
    def cst_c_el_lb_u(m,t,u,i):
        return m.c_el[t,u,i]>=m.P_el_min*m.z_el[t,u,i]
    m.cst_c_el_lb_u = pyo.Constraint(m.T*m.U,m.omega, rule=cst_c_el_lb_u)
    
    def cst_c_el_ub_u(m,t,u,i):
        return m.c_el[t,u,i]<=m.P_el_max*m.z_el[t,u,i]
    m.cst_c_el_ub_u= pyo.Constraint(m.T*m.U, m.omega, rule=cst_c_el_ub_u)


    # Hydrogen production
    def cst_h_prod(m, t, u, l,i):
        return m.m_h_u[t,u,i] <= (m.c_el[t,u,i]*m.A[l]+m.z_el[t,u,i]*m.B[l])*m.N
    m.cst_h_prod = pyo.Constraint(m.T*m.U*m.L,m.omega, rule = cst_h_prod)

    # Hydrogen for methanation
    def cst_h2_methanation(m, t,i):
         return sum(m.m_h_u[t,u,i] for u in m.U) == m.m_h[t,i] +  m.m_h_su[t,i]
    m.cst_h2_methanation = pyo.Constraint(m.T*m.omega, rule = cst_h2_methanation)

    # Hydrogen for methanation start-up
    def cst_h2_methanation_su(m, t,i):
        return (m.m_h_su[t,i] == sum(sum(m.phi_SU[s,j]*m.H*m.z_SU[t-j+m.D_SU[s]+1,s,i] 
                                         for j in range(1, int(m.D_SU[s]) + 1)) 
                                         for s in m.S)*m.N)
    m.cst_h2_methanation_su = pyo.Constraint(m.T*m.omega, rule = cst_h2_methanation_su)
    
    # Methane production
    def cst_ch4_prod(m, t,i):
        return m.m_m[t,i] <= m.R*(m.o_h[t,i]*m.eta_reg + m.m_h_su[t,i]*m.eta_SU)
    m.cst_ch4_prod = pyo.Constraint(m.T*m.omega, rule = cst_ch4_prod)

    # McCormick envelope to linearize the product of m_h and v
    def cst_o_h_lb(m,t,i):
        return m.o_h[t,i] >= 0
    m.cst_o_h_lb = pyo.Constraint(m.T*m.omega, rule = cst_o_h_lb)

    def cst_o_h_dyn_lb(m,t,i):
        return m.o_h[t,i] >= m.m_h[t,i] + m.H*(m.z_m[t,i]-1)
    m.cst_o_h_dyn_lb = pyo.Constraint(m.T*m.omega, rule = cst_o_h_dyn_lb) 
    
    def cst_o_h_dyn_ub(m,t,i):
        return m.o_h[t,i] <= m.m_h[t,i]
    m.cst_o_h_dyn_ub = pyo.Constraint(m.T*m.omega, rule = cst_o_h_dyn_ub)

    def cst_o_h_ub(m,t,i):
        return m.o_h[t,i] <= m.H*m.z_m[t,i]
    m.cst_o_h_ub = pyo.Constraint(m.T*m.omega, rule = cst_o_h_ub)

    #Logical constraints for methane production
    def cst_ch4_logic_1(m,t,i):
        if t == m.T[1]:
            if m.D_0 > 0:
                return m.z_m[t,i] == m.z_SU[t,0,i]
            else: # If GAMMA = 0, the plant can be online at t=1
                return pyo.Constraint.Skip
        else:
            return m.z_m[t,i]-m.z_m[t-1,i]==m.y_SU[t,i]-m.y_SD[t,i]
    m.cst_ch4_logic_1 = pyo.Constraint(m.T*m.omega, rule = cst_ch4_logic_1)

    # MccCormick for h_t * z_m constraints
    def cst_o_SU_lb(m,t,i):
        return m.o_SU[t,i] >= 0
    m.cst_o_SU_lb = pyo.Constraint(m.T*m.omega, rule = cst_o_SU_lb)

    def cst_o_SU_dyn_lb(m,t,i):
        return m.o_SU[t,i] >= (m.M+m.D_0)*m.z_m[t,i]+m.h[t,i]-(m.M+m.D_0)
    m.cst_o_SU_dyn_lb = pyo.Constraint(m.T*m.omega, rule = cst_o_SU_dyn_lb)

    def cst_o_SU_ub(m,t,i):
        return m.o_SU[t,i] <= (m.M+m.D_0)*m.z_m[t,i]
    m.cst_o_SU_ub = pyo.Constraint(m.T*m.omega, rule = cst_o_SU_ub)

    def cst_o_SU_dyn_ub(m,t,i):
        return m.o_SU[t,i] <= m.h[t,i]
    m.cst_o_SU_dyn_ub = pyo.Constraint(m.T*m.omega, rule = cst_o_SU_dyn_ub)

    
    def cst_h_logic(m,t,i):
        if t == m.T[1]:
            return m.h[t,i] == m.D_0
        else:
            return m.h[t,i] == m.h[t-1,i] - m.o_SU[t-1,i] + 1 - m.z_m[t-1,i]
    m.cst_h_logic = pyo.Constraint(m.T*m.omega, rule = cst_h_logic)
    
    def cst_ch4_dyn_ramp_up_1(m,t,s,i):
            return m.h[t,i] <= m.D_DT[s] + (m.M+m.D_0)*(1-m.z_SU[t,s,i])
    m.constraint_dyn_ramp_up_1 = pyo.Constraint(m.T, m.S,m.omega, rule = cst_ch4_dyn_ramp_up_1)

    def cst_ch4_dyn_ramp_up_2(m,t,i):
        return sum(m.z_SU[t,s,i] for s in range(0,Me['NS'])) == m.y_SU[t,i]
    m.constraint_dyn_ramp_up_2 = pyo.Constraint(m.T,m.omega, rule = cst_ch4_dyn_ramp_up_2)

    def cst_ch4_dyn_ramp_up_3(m,t,s,i):
        if t < m.T[m.D_SU[s]+1]:
            return m.z_SU[t,s,i] == 0
        else:
            return pyo.Constraint.Skip
    m.constraint_dyn_ramp_up_3 = pyo.Constraint(m.T, m.S,m.omega, rule = cst_ch4_dyn_ramp_up_3)

     ## Logical constraints for startup and shutdown
    def cst_y_sd_logic(m,t,i):
        return m.y_SD[t,i] <= 1 - m.z_m[t,i]
    m.cst_y_sd_logic = pyo.Constraint(m.T*m.omega, rule = cst_y_sd_logic)

    def cst_y_su_logic(m,t,i):
        return m.y_SU[t,i] <= m.z_m[t,i]
    m.cst_y_su_logic = pyo.Constraint(m.T*m.omega, rule = cst_y_su_logic)

    def cst_z_SU_logic(m,t,s,i):
        if t < m.D_SU[s] or s == 0:
            return pyo.Constraint.Skip
        else:
            return sum(sum(m.z_SU[ti,si,i] for ti in range(t-m.D_SU[s],t)) for si in range(1,s+1)) <= 1
    m.cst_z_SU_logic = pyo.Constraint(m.T, m.S, m.omega, rule = cst_z_SU_logic)

     #Minimum production for methanation
    def cst_ch4_prod_lb(m, t,i):
        return m.m_h[t,i] >= m.z_m[t,i]*0.1
    m.cst_ch4_prod_lb = pyo.Constraint(m.T*m.omega, rule = cst_ch4_prod_lb)
    
    #%% ############# Solve the problem ##################
    # Define solver
    Solver = pyo.SolverFactory(solver)
    if solver == 'gurobi':
        Solver.options['threads'] = config_dict['threads']
        
    SolverResults = Solver.solve(m, tee=True)
    SolverResults.write()

    if config_dict['print_model']==1:
        m.pprint()
    
    comp_time = timer.toc()

    
    #%% ############# Save results ##################
    
    obj_val = m.obj_val()
    
    lambda_p_mean=np.atleast_2d(np.array([Prices['pi_e'][:,t].mean() for t in m.T])).T
    c_el =  np.atleast_2d(np.array([sum(m.c_el[t,u,i].value for u in m.U for i in m.omega) for t in m.T])).T
    c = np.atleast_2d(np.array([sum(m.c[t,i].value for i in m.omega) for t in m.T])).T
    m_h_u =  np.atleast_2d(np.array([sum(m.m_h_u[t,u,i].value for u in m.U for i in m.omega) for t in m.T])).T
    m_h = np.atleast_2d(np.array([sum(m.m_h[t,i].value for i in m.omega) for t in m.T])).T
    m_h_su = np.atleast_2d(np.array([m.m_h_su[t,i].value for t in m.T for i in m.omega])).T
    m_m =  np.atleast_2d(np.array([sum(m.m_m[t,i].value for i in m.omega) for t in m.T])).T
    
    c_el_u = np.reshape(np.array([sum(m.c_el[t,u,i].value for i in m.omega) for t in m.T for u in m.U]), (Prices['N_t'],El['N_u']))
    m_h_u = np.reshape(np.array([sum(m.m_h_u[t,u,i].value for i in m.omega) for t in m.T for u in m.U]), (Prices['N_t'],El['N_u']))
  
    h_t = np.atleast_2d(np.array([sum(m.h[t,i].value for i in m.omega) for t in m.T])).T
    o_SU_t = np.atleast_2d(np.array([sum(m.o_SU[t,i].value for i in m.omega) for t in m.T])).T
    z_SU_tl = np.reshape(np.array([sum(m.z_SU[t,s,i].value for i in m.omega) for t in m.T for s in m.S]), (Prices['N_t'],Me['NS']))
    z_m_t = np.atleast_2d(np.array([sum(m.z_m[t,i].value for i in m.omega) for t in m.T])).T
    y_SU_t = np.atleast_2d(np.array([sum(m.y_SU[t,i].value for i in m.omega) for t in m.T])).T
    y_SD_t = np.atleast_2d(np.array([sum(m.y_SD[t,i].value for i in m.omega) for t in m.T])).T
    z_el = np.atleast_2d(np.array([sum(m.z_el[t,u,i].value for u in m.U for i in m.omega) for t in m.T])).T

    c_ts = np.reshape(np.atleast_2d(np.array([m.c[t,i].value for t in m.T for i in m.omega])),(Prices['N_t'],config_dict['N_scenarios']))
    c_el_ts = np.reshape(np.atleast_2d(np.array([Prices['pi_e'][i,t] for t in m.T for i in m.omega])),(Prices['N_t'],config_dict['N_scenarios']))

    a = np.reshape(np.atleast_2d(np.array([m.a[t,i].value for t in m.T for i in m.omega])),(Prices['N_t'],config_dict['N_scenarios']))
    #b = np.reshape(np.atleast_2d(np.array([m.b[s].value for s in m.omega])),(Prices['N_t'],config_dict['N_scenarios']))
    
    df = pd.DataFrame(np.concatenate((lambda_p_mean, c ,c_el, m_h, m_m, c_el_u, m_h_u, z_el, h_t, o_SU_t, z_m_t,y_SU_t,y_SD_t,z_SU_tl, c_ts, c_el_ts, a), axis=1),
                  columns =['lambda_p_mean','c','c_el','m_h','m_m']+['c_el_u']*El['N_u']+['m_h_u']*El['N_u']+['z_el']+['h_t']+['o_SU_t']+['z_m_t']+['y_SU_t']+['y_SD_t']+[f'delta_tl_{s}' for s in range(Me['NS'])]+[f'c_ts{s}' for s in m.omega]+[f'c_el_ts{s}' for s in m.omega]+[f'a{s}' for s in m.omega])
    
    return obj_val, comp_time, df

