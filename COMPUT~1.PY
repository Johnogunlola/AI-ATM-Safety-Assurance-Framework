"""Recompute paired bootstrap intervals and graph-model differences from Chapter 4 CSVs.
This provides fresh, seeded resampling estimates. Its confidence-interval endpoints may
vary slightly from the post-processing snapshot archived in the Chapter 4 original JSON.
"""
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
DATA=Path(os.environ.get('ATM_CH4_DATA',ROOT/'data'))
RESULTS=Path(os.environ.get('ATM_CH4_OUTPUT',ROOT/'outputs'))
RESULTS.mkdir(exist_ok=True, parents=True)
a=pd.read_csv(DATA/'encounters.csv')
d=pd.read_csv(DATA/'uspace_seeds.csv')
rng=np.random.default_rng(26019)
res=[]
for n in [5,10,20,30]:
    wide=a[a.n==n].pivot(index='seed',columns='policy',values='loss_events').sort_index()
    per_episode_hour = n*12/60
    differences=wide['shield'].to_numpy()-wide['pairwise'].to_numpy()
    bootstrap_means=rng.choice(differences,(20000,len(differences)),replace=True).mean(axis=1)
    ci=np.quantile(bootstrap_means*1000/per_episode_hour,[.025,.975])
    res.append({'aircraft_per_encounter':n,'rate_difference_per_1000_aircraft_hours':round(differences.mean()*1000/per_episode_hour,1), 'bootstrap_95pct_CI':np.round(ci,1).tolist(),'method':'20,000 paired bootstrap draws, seed 26019'})
wide=d.pivot(index='seed',columns='model',values='rmse').sort_index()
loc=wide['Local ridge'].to_numpy();g=wide['Graph-aware ridge'].to_numpy();p=wide['Persistence'].to_numpy()
graph={'relative_mean_rmse_reduction_vs_persistence_pct':float(round(100*(p.mean()-g.mean())/p.mean(),2)), 'relative_mean_rmse_reduction_vs_local_pct':float(round(100*(loc.mean()-g.mean())/loc.mean(),2)),'graph_minus_local_rmse_each_seed':[round(float(v),3) for v in g-loc]}
with open(RESULTS/'inference_recomputed.json','w') as f:json.dump({'paired_bootstrap_CDR':res,'graph_model_differences':graph},f,indent=2)
print(json.dumps({'paired_bootstrap_CDR':res,'graph_model_differences':graph},indent=2))
