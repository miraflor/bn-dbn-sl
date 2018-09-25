import numpy as np, pandas as pd, itertools

vars = list("ABCDEFGHIJKL")
T = 5
obs = 4

'''
db_size = 1000

time_data = np.random.randint(0, T, size=(db_size, 1))
obs_data = np.random.randint(0, obs, size=(db_size, 1))
vars_data = np.random.randint(0, 2, size=(db_size, len(vars)))
data = pd.DataFrame(np.concatenate((time_data,obs_data,vars_data),axis=1), columns=['time','obs']+vars)
data = data.sort_values(by=['time','obs']).reset_index(drop=True)
'''

time_series = list(range(0,T))
obs_series = list(range(0,obs))

#obs_over_time = np.array(np.meshgrid(time_series,obs_series)).T.reshape(-1,2)
obs_over_time = np.array(list(itertools.product(time_series,obs_series)))
vars_data = np.random.randint(0, 2, size=(T*obs, len(vars)))
vars_data = np.random.randint(1, 2, size=(T*obs, len(vars)))
data = pd.DataFrame(np.concatenate((obs_over_time,vars_data),axis=1), columns=['time','obs']+vars)
data = data.sort_values(by=['time','obs']).reset_index(drop=True)

data.ix[6,'D'] = 5

print(data)

obs_in_data = data.loc[data['obs']==1]
print(obs_in_data)

t4_in_obs = obs_in_data.loc[obs_in_data['time']==4]
print(t4_in_obs)

print(obs_in_data.loc[obs_in_data['time']==4].index[0])
