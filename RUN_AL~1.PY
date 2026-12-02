import os, json, time, math
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, pandas as pd
from scipy.stats import beta
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import Ridge
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import mean_absolute_error, mean_squared_error
np.set_printoptions(precision=4)
OUT=os.environ.get('ATM_CH4_OUTPUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs'));os.makedirs(OUT,exist_ok=True)
D={'manifest':{'scope':'Synthetic, method-demonstration experiments only; NOT evaluations of MARL, real VHF ASR, certified ACAS Xu or air traffic controllers','generated_at':'2026-10-11','random_seed_master':26011,'tools':{'numpy':np.__version__}}}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.labelsize':9,'savefig.dpi':190,'figure.facecolor':'white'})

# A - Basic planar kinematic encounter suite; 5-nmi horizontal min at co-altitude.
# Continuous action: heading adjustments ±20°, candidate selector; per 1-min time step.

def resolve_step(pos,vel,goal,mode,minsep=5.0):
 n=len(pos); vnew=vel.copy();
 # Every airplane independently picks preferred heading: direct-to-goal for baseline; look ahead 2 min under same velocity.
 # Heuristic risk = pairwise closest separation; penalize deviations, early turn.
 if mode=='straight': return vnew,0
 interventions=0
 desired=goal-pos
 desired/=np.maximum(np.linalg.norm(desired,axis=1)[:,None],1e-7)
 if mode in ['pairwise','shield']:
  orig=vel/np.linalg.norm(vel,axis=1)[:,None]
  heading=np.arctan2(orig[:,1],orig[:,0]); speed=np.linalg.norm(vel,axis=1)
  for i in range(n):
   rel=pos[i]-np.delete(pos,i,axis=0)
   vv=vel[i]-np.delete(vnew,i,axis=0)
   tau=np.clip(-np.sum(rel*vv,axis=1)/(np.sum(vv*vv,axis=1)+1e-9),0,3)
   mind=np.min(np.linalg.norm(rel+tau[:,None]*vv,axis=1))
   if mind>=minsep+1.0: continue
   # maneuver angles candidate; bigger lookahead if shield.
   cands=np.deg2rad([0,-10,10,-20,20,-35,35])
   bestscore=1e6; best=vel[i]
   for turn in cands:
    c=speed[i]*np.array([np.cos(heading[i]+turn),np.sin(heading[i]+turn)])
    # projected pairwise distances at 1/2/3/4 minutes with other velocity assumptions.
    d=np.linalg.norm(rel[None,:,:]+np.arange(1,5)[:,None,None]*(c[None,None,:]-np.delete(vnew,i,axis=0)[None,:,:]),axis=2)
    if mode=='pairwise':
     # primary immediate collision penalty; moderate angle penalty
     penalty=(np.maximum(0,minsep-d[:2])**2).sum()*10 + 1.3*abs(np.rad2deg(turn))/20
     # target progress penalty
     penalty+=.8*(1-np.dot(c/speed[i],desired[i]))
    else:
     # robust constraint: use 0.35nm radial uncertainty margin and longer forward horizon.
     pen=np.maximum(0,minsep+.35-d)
     penalty=(pen**2).sum()*26 + 1.0*abs(np.rad2deg(turn))/20
     penalty+=.8*(1-np.dot(c/speed[i],desired[i]))
    if penalty<bestscore: bestscore=penalty;best=c
   if np.linalg.norm(best-vel[i])>1e-5: interventions+=1
   vnew[i]=best
 return vnew, interventions

def simulate_one(n,seed,mode,record=False):
 r=np.random.default_rng(seed)
 # encounter starts uniformly around radius 35nm; converge to a central waypoint with jitter
 angles=r.uniform(0,2*np.pi,n); radii=r.uniform(29,36,n)
 pos=np.c_[radii*np.cos(angles),radii*np.sin(angles)]; goal=-1.3*pos # across origin
 d=goal-pos;d/=np.linalg.norm(d,axis=1)[:,None]
 speed=r.uniform(3.3,4.1,n); vel=d*speed[:,None]
 traj=[pos.copy()]; inloss=np.zeros((n,n),bool);los=0;interventions=0
 minima=1e6
 # exposure 12 mins per aircraft
 for t in range(12):
  newv,c=resolve_step(pos,vel,goal,mode)
  interventions+=c
  pos=pos+newv # 1 minute
  vel=newv
  dist=squareform(pdist(pos));np.fill_diagonal(dist,1e6)
  lose=(dist<5)&(~inloss);los+=int(np.triu(lose,1).sum())
  inloss=(dist<5);minima=min(minima,np.min(dist))
  if record:traj.append(pos.copy())
 # total detour relative straight line of same speed: final remaining dist as proxy
 miss=np.linalg.norm(pos-goal,axis=1).mean()
 return {'n':n,'seed':seed,'policy':mode,'loss_events':los,'aircraft_hours':n*12/60,'min_separation_nm':minima,'maneuver_count':interventions,'final_remaining_distance_nm':miss, 'trajectory':np.stack(traj).tolist() if record else None}
A=[]
for n in [5,10,20,30]:
 for s in range(35):
  sd=26011+n*1000+s
  for mode in ['straight','pairwise','shield']:
   A.append(simulate_one(n,sd,mode))
Aframe=pd.DataFrame(A).drop(columns=['trajectory'])
Astats=[]
for (n,mode),g in Aframe.groupby(['n','policy']):
 events=g.loss_events.sum();expo=g.aircraft_hours.sum()
 Astats.append({'density_n':int(n),'policy':mode,'encounters':len(g),'loss_events':int(events),'exposure_aircraft_hours':round(expo,1), 'loss_events_per_1000_aircraft_h':round(1000*events/expo,2),'loss_incidence_encounters_pct':round(100*(g.loss_events>0).mean(),1),'median_min_sep_nm':round(g.min_separation_nm.median(),2),'median_maneuvers_per_episode':round(g.maneuver_count.median(),1),'mean_final_remaining_nm':round(g.final_remaining_distance_nm.mean(),2)})
D['A_CD_R']={'description':'Synthetic 2-D co-altitude planar encounter generator, non-BlueSky; greedy heuristic + longer-horizon robust penalty named shield (NOT a formally verified safety filter), 35 seeds per density; all models use identical scenario seeds. No MARL was trained.','levels':[5,10,20,30],'episodes_per_density':35,'duration_min':12,'separation_nm':5,'rows':Astats,'software':'custom planar Euler motion; 1-min updates; bounded candidate turn angles'}
sel=simulate_one(10,26011+10*1000+2,'straight',True)
sel2=simulate_one(10,26011+10*1000+2,'shield',True)
# Export underlying coordinates for the Chapter 4.1 matched-track chart.
trajrows=[]
for code,episode in [('straight',sel),('shield',sel2)]:
 for t,coordinates in enumerate(episode['trajectory']):
  for aircraft_id,(x,y) in enumerate(coordinates):
   trajrows.append({'policy':code,'seed':episode['seed'],'aircraft':aircraft_id,'minute':t,'x_nm':x,'y_nm':y})
pd.DataFrame(trajrows).to_csv(os.path.join(OUT,'matched_trajectories.csv'),index=False)
fig,axes=plt.subplots(1,2,figsize=(10.2,4.4),sharex=True,sharey=True)
for ax,case,name in zip(axes,[sel,sel2],['Constant-velocity baseline','Longer-horizon heuristic']):
 tr=np.array(case['trajectory']);
 for i in range(10):ax.plot(tr[:,i,0],tr[:,i,1],lw=1.4);ax.scatter(tr[0,i,0],tr[0,i,1],s=11);ax.scatter(tr[-1,i,0],tr[-1,i,1],s=10,marker='x')
 ax.set_title(name);ax.grid(alpha=.22);ax.set_xlabel('Easting (nmi)');ax.set_aspect('equal')
axes[0].set_ylabel('Northing (nmi)');fig.suptitle('Figure 4.1 | Matched synthetic conflict trajectories (10 aircraft)',y=.99);fig.tight_layout();fig.savefig(OUT+'/fig_4_1_encounters.png',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(8.5,4.3))
xs=np.arange(4); bw=.23
for j,mode in enumerate(['straight','pairwise','shield']):
 zz=sorted([u for u in Astats if u['policy']==mode],key=lambda v:v['density_n'])
 ax.bar(xs+(j-1)*bw,[v['loss_events_per_1000_aircraft_h'] for v in zz],width=bw,label={'straight':'No intervention','pairwise':'Pairwise heuristic','shield':'Longer-horizon heuristic'}[mode])
ax.set_xticks(xs,[5,10,20,30]);ax.set_xlabel('Number of co-altitude aircraft per synthetic encounter');ax.set_ylabel('Loss-of-separation entries / 1,000 aircraft-hours');ax.legend(ncol=1,frameon=False);ax.grid(axis='y',alpha=.2);ax.set_title('Figure 4.2 | Separation entries vary with density (simulation only)');fig.tight_layout();fig.savefig(OUT+'/fig_4_2_los_density.png');plt.close(fig)

# B - symbolic clearance perturbations, not speech/signal or ASR.
rng=np.random.default_rng(26012)
B=[]
for noise,p in [('mild',.045),('moderate',.11),('severe',.24)]:
 for i in range(1800):
  slot_count=3 if i%3 else 4
  corrupted=rng.random()<p
  # ~30% corruption makes invalid format; ~30% invalid context; rest plausible in-grammar substitutions
  errtype=(rng.choice(['syntax','context','plausible'],p=[.28,.34,.38]) if corrupted else 'none')
  # model-provided confidence with realistic overlap
  conf=float(np.clip(rng.normal(.88 if not corrupted else .64,.1 if not corrupted else .2),0,1))
  format_valid=(errtype!='syntax');context_valid=(errtype not in ['syntax','context'])
  row={'noise':noise,'id':i,'corrupted':corrupted,'error_type':errtype,'confidence':conf,'frame_correct':not corrupted}
  for mode in ['accept_all','syntax_only','context_abstain']:
   accept=True if mode=='accept_all' else (format_valid if mode=='syntax_only' else (context_valid and conf>=.77))
   B.append({**row,'mode':mode,'accepted':accept,'accepted_error':accept and corrupted})
Bdf=pd.DataFrame(B)
Bstats=[]
for (noise,mode),g in Bdf.groupby(['noise','mode']):
 n=len(g);accept=int(g.accepted.sum());err=int(g.accepted_error.sum())
 Bstats.append({'noise':noise,'mode':mode,'n':n,'accepted':accept,'accepted_errors':err,'coverage_pct':round(100*accept/n,2),'selective_critical_error_pct':round(100*err/accept,2) if accept else None,'unresolved_pct':round(100*(n-accept)/n,2),'all_command_wrong_accepted_pct':round(100*err/n,2)})
D['B_voice']={'description':'5,400 entirely synthetic symbolic clearances across three token-corruption severity strata; 3 policy comparisons; not real VHF audio, WER or ASR evaluation.','n_commands':5400,'prob_corrupt_by_group':{'mild':.045,'moderate':.11,'severe':.24},'confidence_accept_threshold':.77,'rows':Bstats}
fig,ax=plt.subplots(figsize=(8.6,4.3))
for mode in ['accept_all','syntax_only','context_abstain']:
 groups=sorted([x for x in Bstats if x['mode']==mode],key=lambda x:['mild','moderate','severe'].index(x['noise']))
 ax.plot([v['coverage_pct'] for v in groups],[v['selective_critical_error_pct'] for v in groups],'-o',label={'accept_all':'Unconditional','syntax_only':'Syntax filter','context_abstain':'Context + confidence gate'}[mode])
 for v in groups:ax.annotate(v['noise'],(v['coverage_pct'],v['selective_critical_error_pct']),textcoords='offset points',xytext=(4,3),fontsize=7)
ax.grid(alpha=.22);ax.set_xlabel('Accepted-command coverage (%)');ax.set_ylabel('Critical frame error among accepted (%)');ax.set_title('Figure 4.3 | Coverage–risk trade-off in simulated token corruption');ax.legend(frameon=False,loc='upper left');fig.tight_layout();fig.savefig(OUT+'/fig_4_3_risk_coverage.png');plt.close(fig)

# C - ACAS-inspired toy decision table; no actual ACAS-X benchmark. Train tiny MLP on range/altitude/closure.
def cost_table(X):
 r=X[:,0];h=X[:,1];cl=X[:,2]
 rnext=r-cl*.5
 C=[]
 for a in [-1,0,1]:
  hn=h+a*500
  # Gaussian penalty for future near-conflict + turn cost; deliberately smooth surrogate
  z=(5-rnext)/.95
  horiz=1/(1+np.exp(-np.clip(z,-30,30)))
  z2=(1000-np.abs(hn))/180
  vert=1/(1+np.exp(-np.clip(z2,-30,30)))
  C.append(80*horiz*vert+3.2*abs(a)+.05*np.abs(hn-h)/1000)
 return np.column_stack(C)
rng=np.random.default_rng(26013)
Xtr=np.column_stack([rng.uniform(0,15,19000),rng.uniform(-2400,2400,19000),rng.uniform(0,8,19000)])
Xte=np.column_stack([rng.uniform(0,15,10000),rng.uniform(-2400,2400,10000),rng.uniform(0,8,10000)])
ytr=np.argmin(cost_table(Xtr),axis=1);yte=np.argmin(cost_table(Xte),axis=1)
clf=MLPClassifier(hidden_layer_sizes=(30,20),activation='relu',solver='adam',random_state=26013,max_iter=140,early_stopping=True,validation_fraction=.14,n_iter_no_change=9)
# input standardize manually; train/predict exactly same transform
scale=np.array([15,2400,8.]);Xt=Xtr/scale;Xv=Xte/scale
clf.fit(Xt,ytr);yp=clf.predict(Xv); cte=cost_table(Xte)
acc=(yp==yte);regret=cte[np.arange(len(yp)),yp]-np.min(cte,axis=1)
# define high-regret: more than 10 synthetic cost units; not a collision guarantee
bad=regret>10
# exact reference-table check on quantized evaluation mesh, not proof on continuous space
mesh=np.array(np.meshgrid(np.linspace(0,15,61),np.linspace(-2400,2400,81),np.array([0,2,4,6,8]),indexing='ij')).reshape(3,-1).T
ref=np.argmin(cost_table(mesh),axis=1);pred=clf.predict(mesh/scale)
cm=cost_table(mesh)
remesh=cm[np.arange(len(mesh)),pred]-np.min(cm,axis=1)
# use exact toy table guard, no independent safety case; retains 100% toy decisions by construction
# memory reference toy grid float32 Q-value count; can compare unquantized 3 Q values
reference_nbytes=len(mesh)*3*4
model_params=sum(x.size for x in clf.coefs_)+sum(x.size for x in clf.intercepts_)
mlp_bytes=model_params*8

# Training/testing states generated for the toy (NOT actual ACAS Xu) classifier.
for split,Xall,yall in [('train',Xtr,ytr),('test',Xte,yte)]:
 q=cost_table(Xall)
 cols={'split':np.repeat(split,len(Xall)),'range_nmi':Xall[:,0], 'relative_altitude_ft':Xall[:,1], 'closure_nmi_per_min':Xall[:,2], 'cost_descend':q[:,0], 'cost_maintain':q[:,1], 'cost_climb':q[:,2], 'reference_action_id':yall}
 if split=='test':
  cols['predicted_action_id']=yp
  cols['regret_toy_cost_units']=regret
 pd.DataFrame(cols).to_csv(os.path.join(OUT,'toy_acas_'+split+'.csv'),index=False)
pd.DataFrame({'range_nmi':mesh[:,0], 'relative_altitude_ft':mesh[:,1], 'closure_nmi_per_min':mesh[:,2], 'reference_action_id':ref,'predicted_action_id':pred,'regret_toy_cost_units':remesh}).to_csv(os.path.join(OUT,'toy_acas_verification_mesh.csv'),index=False)
D['C_surrogate']={'description':'ACAS-inspired synthetic cost table, 3 advisory labels -1/0/+1, closed-form risk model; NOT an ACAS Xu implementation, actual table, pilot dynamic model, or formal verification','train_n':len(Xtr),'test_n':len(Xte),'class_counts_train':dict(zip([str(k) for k in np.unique(ytr)],[int((ytr==k).sum()) for k in np.unique(ytr)])),'test_action_agreement_pct':round(100*acc.mean(),2),'median_regret_cost_units':round(np.median(regret),4),'p95_regret_cost_units':round(np.quantile(regret,.95),4),'max_regret_cost_units':round(np.max(regret),4),'high_regret_gt10_pct':round(100*bad.mean(),2),'mesh_states':len(mesh),'mesh_agreement_pct':round(100*(ref==pred).mean(),2),'mesh_high_regret_gt10_count':int((remesh>10).sum()),'mesh_mismatch_count':int((ref!=pred).sum()),'table_reference_bytes':reference_nbytes,'mlp_float64_param_bytes':mlp_bytes,'compression_factor':round(reference_nbytes/mlp_bytes,2),'model_parameters':int(model_params),'accuracy_not_operational_safety':True}
fig,axes=plt.subplots(1,2,figsize=(10.2,4.2))
# fix closing velocity 4nm/min, scatter all grid r/h
xh=np.array(np.meshgrid(np.linspace(0,15,181),np.linspace(-2400,2400,141),indexing='ij')).reshape(2,-1).T
X=np.c_[xh,np.full(len(xh),4.)]
rref=np.argmin(cost_table(X),axis=1);rpred=clf.predict(X/scale)
for ax,lab,y in zip(axes,['Reference toy decision','Learned approximation'],[rref,rpred]):
 arr=y.reshape(181,141).T
 im=ax.imshow(arr,extent=(0,15,-2400,2400),origin='lower',aspect='auto',interpolation='nearest',cmap='coolwarm',vmin=0,vmax=2)
 ax.set_title(lab);ax.set_xlabel('Current horizontal separation (nmi)')
axes[0].set_ylabel('Relative altitude (ft)');fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.025,pad=.02,label='Action ID (0=descend,1=maintain,2=climb)');fig.suptitle('Figure 4.4 | Synthetic advisory decision regions: closure = 4 nmi/min');fig.subplots_adjust(left=.075,right=.89,top=.86,bottom=.16,wspace=.2);fig.savefig(OUT+'/fig_4_4_toy_acas_map.png');plt.close(fig)

# D - stylized U-space graph experiment. 15 nodes, three replicates, 330 timesteps each.
# Generate endogenous neighbor diffusion, node seasonality, exogenous rain/event shocks.
import torch
from torch import nn
torch.set_num_threads(1)
class MiniGraphNet(nn.Module):
 def __init__(self):
  super().__init__();self.ff=nn.Sequential(nn.Linear(5,20),nn.ReLU(),nn.Linear(20,1))
 def forward(self,x):return self.ff(x).squeeze(-1)

def make_graph(seed):
 rng=np.random.default_rng(seed);N=15
 G=nx.watts_strogatz_graph(N,4,.24,seed=seed)
 adj=nx.to_numpy_array(G);adj=adj/adj.sum(1,keepdims=True)
 T=360;ymat=np.zeros((T,N));bas=rng.uniform(5,12,N);step=rng.uniform(0,2*np.pi,N)
 ymat[0]=bas+5
 cap=rng.uniform(12.5,17,N)
 weather=rng.uniform(0,1,T)
 for t in range(1,T):
  cyc=3.2*np.sin(2*np.pi*t/32+step)
  gshot=5 if t%43 in [0,1,2,3] else 0
  # heterogeneous changes and noise
  demand=.52*ymat[t-1]+.23*(adj@ymat[t-1])+.25*bas+cyc*.45+gshot-1.7*weather[t]+rng.normal(0,2.5,N)
  ymat[t]=np.clip(demand,0,45)
 return adj,ymat,cap,weather

def graph_features(adj,y,t):
 n=y.shape[1]
 lag=y[t-1];lag2=y[t-2];nbr=adj@lag;nbr2=adj@lag2
 cyc=np.repeat(np.sin(2*np.pi*t/32),n)
 node=np.arange(n)
 return np.c_[lag,lag2,nbr,nbr2,cyc]

Drows=[];graph_trace=None; graph_example=None; graph_series_rows=[];graph_edges=[];graph_test_predictions=[]
for seed in [26014,26015,26016,26017]:
 adj,Y,capacity,weather=make_graph(seed);T,N=Y.shape
 for t in range(T):
  for node in range(N):
   graph_series_rows.append({'seed':seed,'time_step':t,'node':node,'synthetic_load':Y[t,node],'toy_capacity':capacity[node],'weather':weather[t]})
 for i in range(N):
  for j in range(N):
   if adj[i,j]>0:graph_edges.append({'seed':seed,'from_node':i,'to_node':j,'normalised_weight':adj[i,j]})
 # no look ahead leakage; split chronological
 feats=np.array([graph_features(adj,Y,t) for t in range(2,T)])
 truths=Y[2:];training=feats[:215];testing=feats[270:]; trtarget=truths[:215];tetarget=truths[270:]
 def normX(a):return a
 # ridge raw lags no graph
 xr=training[:,:,:2].reshape(-1,2);xrt=testing[:,:,:2].reshape(-1,2)
 lR=Ridge(alpha=40).fit(xr,trtarget.reshape(-1));pr=lR.predict(xrt).reshape(tetarget.shape)
 # ridge with graph neighboring lags
 lG=Ridge(alpha=40).fit(training.reshape(-1,5),trtarget.reshape(-1));pg=lG.predict(testing.reshape(-1,5)).reshape(tetarget.shape)
 # graph-aware net trained on synthetic data
 torch.manual_seed(seed)
 xtr=torch.tensor(training.reshape(-1,5)/25,dtype=torch.float32);ytrt=torch.tensor(trtarget.reshape(-1)/25,dtype=torch.float32)
 xte=torch.tensor(testing.reshape(-1,5)/25,dtype=torch.float32)
 net=MiniGraphNet();opt=torch.optim.Adam(net.parameters(),lr=.015,weight_decay=.006)
 for epoch in range(140):
  net.train(); opt.zero_grad(); pred=net(xtr); loss=torch.mean((pred-ytrt)**2);loss.backward();opt.step()
 with torch.no_grad():pn=(net(xte).numpy()*25).reshape(tetarget.shape)
 pers=testing[:,:,0]
 for name,pred in [('Persistence',pers),('Local ridge',pr),('Graph-aware ridge',pg),('Graph-feature neural net',pn)]:
  rmse=float(np.sqrt(np.mean((pred-tetarget)**2)));mae=float(np.mean(np.abs(pred-tetarget)))
  capacity_mat=np.tile(capacity[None,:],(len(tetarget),1))
  real_over=tetarget>capacity_mat;pred_over=pred>capacity_mat
  TP=np.sum(real_over&pred_over);FN=np.sum(real_over&(~pred_over));FP=np.sum((~real_over)&pred_over)
  Drows.append({'seed':seed,'model':name,'rmse':rmse,'mae':mae,'overload_recall_pct':round(100*TP/(TP+FN),2) if TP+FN else None,'false_alerts':int(FP),'true_overloads':int(TP+FN),'n_predictions':int(pred.size)})
 for t in range(len(tetarget)):
  for node in range(N):
   graph_test_predictions.append({'seed':seed,'time_step':t+272,'node':node,'actual_load':tetarget[t,node], 'toy_capacity':capacity[node], 'persistence':pers[t,node], 'local_ridge':pr[t,node], 'graph_ridge':pg[t,node], 'graph_feature_mlp':pn[t,node]})
 if seed==26014:graph_trace={'target':tetarget[:,2].tolist(),'models':{'Persistence':pers[:,2].tolist(),'Local ridge':pr[:,2].tolist(),'Graph-aware ridge':pg[:,2].tolist(),'Graph-feature neural net':pn[:,2].tolist()},'capacity':float(capacity[2])};graph_example=adj.copy()
DS=pd.DataFrame(Drows)
pd.DataFrame(graph_series_rows).to_csv(os.path.join(OUT,'uspace_node_timeseries.csv'),index=False)
pd.DataFrame(graph_edges).to_csv(os.path.join(OUT,'uspace_network_edges.csv'),index=False)
pd.DataFrame(graph_test_predictions).to_csv(os.path.join(OUT,'uspace_test_predictions.csv'),index=False)
D['D_uspace']={'description':'15-node stylized uncrewed corridor network; Watts–Strogatz adjacency; endogenous node/neighbor diffusion; chronological train first 215 / gap 55 / test final 88 timesteps; 4 independent seeds; graph-aware ridge and graph-feature MLP (not full message-passing GNN). Not real U-space traffic.','simulation_timesteps':360,'train_n_time':215,'gap_n_time':55,'test_n_time':88,'nodes':15,'seeds':[26014,26015,26016,26017],'rows':[{'model':k,'mean_rmse':round(float(v.rmse.mean()),3),'sd_rmse':round(float(v.rmse.std(ddof=1)),3),'mean_mae':round(float(v.mae.mean()),3),'mean_overload_recall_pct':round(float(v.overload_recall_pct.mean()),2),'mean_false_alerts_per_test':round(float(v.false_alerts.mean()),2)} for k,v in DS.groupby('model')], 'raw_rows':Drows,'actual_GNN_trained':False}
fig,ax=plt.subplots(figsize=(10,4.25))
vals=list(graph_trace['target']);ax.plot(vals,label='Realised synthetic load',lw=2,color='#111827');
for name in ['Persistence','Graph-aware ridge','Graph-feature neural net']:
 ax.plot(graph_trace['models'][name],label=name,lw=1.2,alpha=.8)
ax.axhline(graph_trace['capacity'],ls='--',c='firebrick',label='Toy corridor capacity')
ax.set_title('Figure 4.5 | Held-out synthetic demand, one graph node (seed 26014)');ax.set_xlabel('Test time step (arbitrary units)');ax.set_ylabel('Vehicles / synthetic interval');ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8,frameon=False);fig.tight_layout();fig.savefig(OUT+'/fig_4_5_uspace_forecast.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8.4,4))
mdl=['Persistence','Local ridge','Graph-aware ridge','Graph-feature neural net'];means=[];err=[]
for name in mdl:
 r=DS[DS.model==name];means.append(r.rmse.mean());err.append(r.rmse.std(ddof=1))
ax.bar(np.arange(4),means,yerr=err,capsize=4,color=['#b5c4d1','#789bb8','#246a91','#43a393']);ax.set_xticks(np.arange(4),['Persistence','Local ridge','Graph-aware\nridge','Graph-feature\nneural net']);ax.set_ylabel('RMSE (synthetic vehicles / interval)');ax.set_title('Figure 4.6 | Demand-forecast error, 4 independent graph seeds');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(OUT+'/fig_4_6_uspace_rmse.png');plt.close(fig)

# E simulated runtime guard / authority boundary, controllability sensitivity, not human study.
rng=np.random.default_rng(26018)
E=[]
for i in range(6000):
 typ=rng.choice(['normal','out_of_grammar','context_mismatch','unsafe_action','timeout'],p=[.73,.07,.08,.07,.05])
 checks={'grammar':typ!='out_of_grammar','context':typ!='context_mismatch','safety_envelope':typ!='unsafe_action','response_within_budget':typ!='timeout'}
 outcome='human_review' if not all(checks.values()) else 'non_operational_display'
 E.append({'fault_type':typ,'safe_boundary_action':outcome,'gate_pass':all(checks.values())})
Edf=pd.DataFrame(E);Edf.to_csv(os.path.join(OUT,'runtime_gate_cases.csv'),index=False);Er=Edf.groupby('fault_type').agg(n=('gate_pass','size'),passed=('gate_pass','sum'))
D['E_guard']={'description':'Deterministic mock dispatch gate with scripted fault classes; toy logic (fault label directly determines validity) creates a functional smoke test only, not independent assurance evidence; no ATCO participants and no real FDPS connection.','requests':6000,'counts':Er.reset_index().to_dict('records'),'total_passed':int(Edf.gate_pass.sum()),'total_blocked':int((~Edf.gate_pass).sum()),'faults_escaped':int(Edf[(Edf.fault_type!='normal')&(Edf.gate_pass)].shape[0])}

# CIs convenience functions (Wilson, not account over clustering), stats A scenario bootstrap rate paired
from scipy.stats import norm

def wilson(k,n,z=1.959963984540054):
 if n==0:return [None,None]
 p=k/n;den=1+z*z/n;cent=(p+z*z/(2*n))/den; half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return [round(float(cent-half),5),round(float(cent+half),5)]
D['B_voice']['wilson_critical_accepted_error_ci']=[{'noise':r['noise'],'mode':r['mode'],'95pct_CI_probability':wilson(r['accepted_errors'],r['accepted'])} for r in Bstats]
D['C_surrogate']['agreement_wilson_95pct_ci']=wilson(int(acc.sum()),len(acc))
D['meta']={'interpretation':'All measurements are actual numeric outputs from explicitly specified *toy* simulation scripts. They cannot be substituted for work packages or real operational evaluation.','model_versions':{'sklearn':__import__('sklearn').__version__,'torch':torch.__version__,'matplotlib':matplotlib.__version__},'algorithm_notes':{'A':'Not MARL or BlueSky; planar independent heading heuristics, not safety-guaranteed','B':'No ASR trained; token-channel and decision gate','C':'Simple synthetic cost-to-go label, neural multi-class model; no genuine ACAS X proof','D':'Graph-feature neural net receives precomputed neighbor aggregates, not end-to-end message-passing GNN; 4 seeds and small sample','E':'Oracle-like injected faults are known to test harness; tautological blocker test'}}
with open(OUT+'/results.json','w') as f:json.dump(D,f,indent=2,default=float)
Aframe.to_csv(OUT+'/encounters.csv',index=False);Bdf.to_csv(OUT+'/synthetic_commands.csv',index=False);DS.to_csv(OUT+'/uspace_seeds.csv',index=False)
print('RESULTS A:');print(pd.DataFrame(Astats).to_string(index=False))
print('RESULTS B:');print(pd.DataFrame(Bstats).to_string(index=False))
print('C',D['C_surrogate'])
print('D',D['D_uspace']['rows'])
print('E',D['E_guard'])
