import model_reformulated
import model_deterministic
import model_OOS
import model_DRO

def solve_fun(config_dict,El,Me,Prices):
        if config_dict['model'] == 'reformulated':
            obj_val, comp_time, df = model_reformulated.model_reformulated(config_dict,El,Me,Prices)
            return obj_val, comp_time, df
        elif config_dict['model'] == 'deterministic':
            obj_val, comp_time, df = model_deterministic.model_deterministic(config_dict,El,Me,Prices)
            return obj_val, comp_time, df
        elif config_dict['model'] == 'DRO':
            obj_val, comp_time, df = model_DRO.model_DRO(config_dict,El,Me,Prices)
            return obj_val, comp_time, df

def solve_OSS(m,config_dict,El,Me,Prices,p_fixed):
        obj_val, comp_time, df = model_OOS.model_OOS(m,config_dict,El,Me,Prices,p_fixed)
        return obj_val, comp_time, df

def model_OSS_template(config_dict,El,Me,Prices,p_fixed):
        m = model_OOS.model_OOS_template(config_dict,El,Me,Prices,p_fixed)
        return m
