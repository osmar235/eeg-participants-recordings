"""Print layouts for the corrected manuscript. Run after preparation and scripts 38 and 33."""
from pathlib import Path
import sys, importlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.legend
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
base=importlib.import_module('26_manuscript_figures')
ink='#162e48'
blue='#18579c'
teal='#007968'
orange='#bf4c15'
pale='#eff5fa'

def design(out):
    fig=plt.figure(figsize=(6.4,6.1))
    a=fig.add_axes([0,0,1,1]);a.set(xlim=(0,640),ylim=(610,0));a.axis('off')
    def rect(x,y,w,h,c):
        a.add_patch(Rectangle((x,y),w,h,color=c,lw=0))
    def txt(x,y,s,b=False,c=ink,size=9.6,ha='left'):
        a.text(x,y,s,ha=ha,va='center',color=c,fontsize=size,weight='bold' if b else 'normal')
    def head(x,y,w,s):
        rect(x,y,w,29,ink);txt(x+10,y+14,s,True,'white',10.5)
    rect(4,5,348,202,pale);rect(362,5,274,202,pale)
    head(4,5,348,'1   Training sample')
    head(362,5,274,'2   Models and outcomes')
    txt(15,51,'N participants, K recordings each',True)
    txt(15,73,'N = 25, 50, 100, 200, 400 or 800')
    txt(15,96,'Example for Tier 2 (K = 3)',True)
    for y,s in [(119,'Participant 1'),(144,'Participant 2'),(169,'Participant N')]:
        txt(15,y,s)
        for j,(st,c) in enumerate([('Rest',blue),('Movie',teal),('Visual',orange)]):
            rect(143+67*j,y-10,61,20,c);txt(174+67*j,y,st,True,'white',9,'center')
    txt(15,194,'Tasks drawn once per sample and K.',False,ink,9)
    for y,s,b in [(52,'Tier 1    K = 1, 2, 3 or 5',1),(74,'Rest and four movies (pool of 1,601)',0),(94,'Ridge regression and ShallowNet',0),(120,'Tier 2    K = 1, 2, 3, 5 or 7',1),(142,'Two more visual tasks (pool of 1,001)',0),(162,'Ridge regression',0),(190,'Outcomes    Age and sex',1)]:
        txt(373,y,s,b,size=9.2)
    head(4,217,632,'3   Evaluation in participants excluded from training')
    txt(14,264,'Question 1',True,blue);txt(116,264,'All 600 test participants provide resting state EEG only.')
    txt(14,290,'Question 2',True,teal);txt(116,290,'Complete recordings are available for 445 participants in Tier 1')
    txt(116,310,'and 274 in Tier 2. The same participants are used for A, B and C.')
    for i,row in enumerate([('Protocol','Training','Testing'),('A','Resting state only','Resting state only'),('B','K recordings','Resting state only'),('C','K recordings','Same K recordings, predictions averaged')]):
        y=337+i*24
        if i%2==0:rect(4,y-12,632,24,pale)
        for j,s in enumerate(row):txt([14,116,303][j],y,s,i==0 or j==0)
    head(4,432,632,'4   How many resting state participants yield the same accuracy?')
    txt(14,484,'Participant equivalent (PE)',True)
    txt(14,511,'For each N and K, locate the test accuracy')
    txt(14,532,'on the resting state curve (K = 1). The')
    txt(14,553,'corresponding number of participants is PE.')
    txt(14,583,'PE/N > 1 indicates a gain from extra recordings.',True,teal,9.1)
    b=fig.add_axes([.635,.061,.31,.142])
    b.grid(False)
    x=np.linspace(0,1,100);y=1-np.exp(-2.4*x)
    b.plot(x,y,color=blue);b.plot([.25,.55,.55],[.733,.733,0],'--',color=ink,lw=1)
    b.plot(.25,.733,'o',color=teal);b.text(.25,.85,'N, K',ha='center',fontsize=9,color=teal)
    b.text(.78,.55,'K = 1',ha='center',fontsize=9,color=blue)
    b.set(xticks=[.25,.55],xticklabels=['N','PE'],yticks=[],ylim=(0,1.08),xlim=(0,1))
    b.set_ylabel('Accuracy',fontsize=9);b.tick_params(labelsize=9,pad=1)
    txt(506,600,'Training participants',False,ink,9,'center')
    export(fig,out,'fig1_design')

def export(fig,out,name):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    visible=[t for ax in fig.axes if ax.axison for axis in (ax.xaxis,ax.yaxis)
             for loc,t in zip(axis.get_majorticklocs(),axis.get_majorticklabels())
             if min(axis.get_view_interval())<=loc<=max(axis.get_view_interval())]
    visible+=list(fig.texts)+[t for ax in fig.axes for t in ax.texts]
    visible+=[t for ax in fig.axes if ax.axison for t in [ax.xaxis.label,ax.yaxis.label,ax._left_title]]
    visible+=[t for lg in fig.findobj(matplotlib.legend.Legend) for t in lg.get_texts()]
    for t in visible:
        if not t.get_visible() or not t.get_text(): continue
        r=t.get_window_extent(renderer)
        if r.width>0 and (r.x0<0 or r.y0<0 or r.x1>fig.bbox.width or r.y1>fig.bbox.height):
            print(name,'check edges:',t.get_text(),r.bounds)
    for ext in ('pdf','png'):
        fig.savefig(out/(name+'.'+ext),dpi=600,bbox_inches=None)
    plt.close(fig)

def geometry(fig):
    return [np.asarray(x,dtype=float).tobytes() for ax in fig.axes for l in ax.lines for x in l.get_data()]+[path.vertices.tobytes() for ax in fig.axes for c in ax.collections for path in c.get_paths()]+[np.asarray(c.get_offsets()).tobytes() for ax in fig.axes for c in ax.collections]

def layout(fig,out,name):
    original=geometry(fig)
    key=name.split('_')[0][3:]
    aa=fig.axes
    for t in list(fig.texts)+list(fig.legends): t.remove()
    for a in aa:
        if a.legend_:a.legend_.remove()
        for t in list(a.texts):t.remove()
        a.tick_params(labelsize=9.4,pad=3,colors=ink)
        a.grid(axis='x',visible=False)
        a.grid(axis='y',color='#dbe3ea',lw=.65)
        a.xaxis.label.set_size(9.8);a.yaxis.label.set_size(9.8)
        for l in a.lines:
            if l.get_color()=='#86b6ef':l.set_color('#498ac5')
        for c in a.collections:
            if len(c.get_edgecolor()) and np.allclose(c.get_edgecolor()[0,:3],[134/255,182/255,239/255],atol=.002):c.set_edgecolor('#498ac5')
    def box(h):
        fig.set_size_inches(6.4,h)
    def title(i,s):
        a=aa[i];a.set_title(('ABCD'[i]+'   ' if len(aa)>1 else '')+s,loc='left',weight='bold',fontsize=10.1,color=ink,pad=8)
        a.set_title('')
    def leg(a,y,labels=None,cols=2,handles=None):
        hh,ll=a.get_legend_handles_labels()
        fig.legend(hh if handles is None else handles,ll if labels is None else labels,ncol=cols,loc='lower center',bbox_to_anchor=(.5,y),fontsize=9.3,columnspacing=1.25,handlelength=2,handletextpad=.55,borderaxespad=0,labelspacing=.52)
    def quad(h,bottom):
        box(h)
        height=(.93-bottom-.145)/2
        for i,a in enumerate(aa):
            a.set_position([.119+.47*(i%2),bottom+(height+.145)*(1-i//2),.382,height])
            a.set_xlabel('Training participants (N)' if i>1 else '')
            if i<2:a.tick_params(labelbottom=False)
            a.yaxis.set_major_locator(MaxNLocator(5))
    if key in ('2','3','4','S1','S2'):
        quad(*{'2':(6.4,.246),'3':(5.9,.187),'4':(5.55,.148),'S1':(5.25,.15),'S2':(5.25,.15)}[key])
        for i,a in enumerate(aa):
            target='Age' if i<2 else 'Sex'
            models={'2':['Ridge','ShallowNet, K = 5'],'3':['Ridge','ShallowNet (35 ep)'],'4':['Rest only at test','Same tasks at test'],'S1':['Task indicator','Within-task scaling'],'S2':['Ridge','ShallowNet (35 ep)']}
            title(i,target+'  /  '+models[key][i%2])
            if i%2==0:a.set_ylabel('PE per participant' if key in ('2','S1') else ('MAE reduction (years)' if i==0 else 'AUC gain'))
        if key=='2':
            leg(aa[0],.135,['Ridge, K = 2','Ridge, K = 3','Ridge, K = 5'],3)
            leg(aa[1],0,['Five recordings vs. rest, both at 35 epochs','Five recordings vs. rest, equal updates','Rest with extra updates vs. rest at 35 epochs'],1)
        elif key=='3':leg(aa[1],0,['Training (B minus A)','Testing (C minus B)','Overall (C minus A)','Equal test time (C minus A)'])
        elif key=='4':leg(aa[0],0,['Rest + 2 movies','Rest + 2 visual tasks','All 7 recordings'],3)
        else:leg(aa[0],0,['K = 2','K = 3','K = 5'],3)
    elif key=='5':
        box(6.05)
        for i,a in enumerate(aa):
            a.set_position([.116+.47*i,.623,.38,.307] if i<2 else [.12,.103,.85,.30])
            a.set_xlim(-1.6,635)
            a.set_xticks([0,15,30,60,120,480] if i<2 else sorted(a.get_xticks()))
            a.set_xticklabels([str(int(x)) for x in a.get_xticks()],rotation=0,fontsize=9)
            a.set_xlabel('Recruitment cost (EEG minutes)' if i==2 else '')
            a.set_ylabel(['Relative cost','Relative cost','Assessed participants\nper training participant'][i])
            title(i,['Age  /  Ridge','Sex  /  Ridge','Sex  /  Break-even point after training'][i])
            a.yaxis.set_major_locator(MaxNLocator(5))
        fig.text(.54,.546,'Recruitment cost (EEG minutes)',ha='center',fontsize=9.8)
        leg(aa[0],.473,cols=3)
        aa[2].legend(loc='upper left',fontsize=9.4)
    elif key=='6':
        box(3.45)
        for i,a in enumerate(aa):
            a.set_position([.232+.40*i,.265,.328,.62])
            a.set_ylim(4.42,-.42);a.set_yticks(range(5))
            a.set_yticklabels(['Resting state','Despicable Me','Diary of a\nWimpy Kid','Fun with Fractals','The Present'] if not i else ['']*5,fontsize=9.2)
            a.tick_params(axis='y',length=0)
            title(i,['Age','Sex'][i]);a.set_xlabel(['MAE (years)','AUC'][i])
            a.set_xlim([(1.77,2.29),(.85,.93)][i])
            a.set_xticks([[1.8,1.9,2.0,2.1,2.2],[.86,.88,.90,.92]][i])
            for j,l in enumerate(a.lines):l.set_markersize(7);l.set_marker(['o','D'][j])
        leg(aa[0],.0)
    elif key=='7':
        quad(6.3,.203)
        for i,s in enumerate(['Age  /  Ridge','Sex  /  Ridge','Age  /  Worse than mean','Sex  /  AUC at or below 0.5']):
            title(i,s)
            if i<2:
                aa[i].set_ylabel(['Test MAE (years)','Test AUC'][i])
                aa[i].collections[0].set_alpha(.55)
            else:aa[i].set_ylim(-.04*aa[i].get_ylim()[1],aa[i].get_ylim()[1]*.72)
        leg(aa[0],.072,['Individual studies','Central 95%','Mean'],3)
        leg(aa[2],.011,['Ridge','Ridge, collapsed','ShallowNet, 280 epochs'],3)
    elif key=='8':
        box(3.8);a=aa[0];a.set_position([.12,.23,.85,.66])
        title(0,'Age  /  Ridge, N = 400 training participants')
        leg(a,0,cols=3)
    elif key in ('9','S3','S4'):
        h={'9':4.8,'S3':4.1,'S4':3.9}[key]
        box(h)
        bottom={'9':.339,'S3':.331,'S4':.316}[key]
        for i,a in enumerate(aa):
            a.set_position([.115+.475*i,bottom,.377,.90-bottom])
            title(i,['Age','Sex'][i]);a.set_ylabel(['Test MAE (years)','Test AUC'][i])
            a.yaxis.set_major_locator(MaxNLocator(5))
            if key=='S4':
                for j,l in enumerate(a.lines):
                    l.set_color(['#72a9d6','#498fc4','#1673a2','#0c517f','#153960','#0a193c'][j])
                    l.set_marker('os^DvP'[j])
        if key=='9':leg(aa[0],.042,cols=2)
        elif key=='S3':leg(aa[0],.044,cols=2)
        else:leg(aa[0],.038,cols=3)
    else:raise ValueError(name)
    assert original==geometry(fig),name
    export(fig,out,name)

if __name__=='__main__':
    plt.rcParams['savefig.bbox']=None
    old_style=base.style
    def style():
        old_style()
        plt.rcParams['savefig.bbox']=None
    base.style=style
    base.draw_design=design
    base.save=layout
    sys.argv=[base.__file__,'--in-root','sandbox/r9','--out-root','sandbox/print']
    base.main()
    import json
    from hashlib import sha256
    destination=Path('sandbox/print/26_manuscript_figures')
    manifest={'layout':Path(__file__).name,'sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
              'inputs':json.loads((destination/'run_manifest.json').read_text())['inputs'],
              'dpi':600,'width_in':6.4,'coordinate_checks':'unchanged from script 26 for all plotted series'}
    (destination/'print_manifest.json').write_text(json.dumps(manifest,indent=2))

