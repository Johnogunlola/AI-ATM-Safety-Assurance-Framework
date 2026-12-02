import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig,ax=plt.subplots(figsize=(10,3.8));ax.set_xlim(0,10);ax.set_ylim(0,4);ax.axis('off')

def node(x,y,w,h,title,sub,color):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.07',facecolor=color,edgecolor='#2b4b5b',linewidth=1.2);ax.add_patch(p)
 ax.text(x+w/2,y+h*.67,title,ha='center',va='center',fontsize=10,fontweight='bold',color='#173547')
 ax.text(x+w/2,y+h*.29,sub,ha='center',va='center',fontsize=8,color='#273e4a')

def arrow(x1,y1,x2,y2,color='#576d7e'):
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,linewidth=1.4,color=color))
node(.25,1.82,1.65,1.02,'Candidate AI output','Untrusted / advisory','#e9f2f5')
node(2.27,1.82,1.47,1.02,'Semantic checks','Role / context','#e9f2f5')
node(4.12,1.82,1.47,1.02,'Safety checks','Envelope / freshness','#e9f2f5')
node(6,1.82,1.45,1.02,'Decision gate','PASS or ABSTAIN','#d7ecf0')
node(8,2.5,1.78,1.0,'PASS → display','Non-operational only','#def0e4')
node(8,.62,1.78,1.0,'FAIL → review','Human re-validation','#fce9e0')
arrow(1.92,2.32,2.23,2.32);arrow(3.78,2.32,4.08,2.32);arrow(5.63,2.32,5.95,2.32);arrow(7.48,2.53,7.96,2.86);arrow(7.48,2.1,7.96,1.15)
ax.text(5.0,.7,'All checks are logical *demonstration* gates, not independently certified monitors',ha='center',fontsize=9,color='#a23932',style='italic')
ax.text(5,3.65,'Figure 4.7 | Abstract authority boundary and fail-to-review behaviour',ha='center',fontsize=12,fontweight='bold',color='#173547')
fig.tight_layout();fig.savefig(__import__('os').path.join(__import__('os').environ.get('ATM_CH4_OUTPUT', __import__('os').path.join(__import__('os').path.dirname(__file__), '..', 'outputs')),'fig_4_7_assurance_gate.png'),dpi=220,bbox_inches='tight');plt.close(fig)
