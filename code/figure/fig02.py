from common import *

STEM='Fig02_Nested_Evaluation_Protocol'
def make():
    cfg=config();source('code/heads.py');source('code/evaluate.py');source('code/features.py')
    assert cfg['outer_folds']==5 and cfg['inner_folds_per_outer']==4 and cfg['seeds']==list(SEEDS)
    fig,ax=figure(height=4.15); ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    nodes=[
       (.50,.93,.93,.09,'Frozen image encoders → fixed features per image\nDuplicate groups stay intact in each split'),
       (.50,.79,.93,.09,'Five repetitions (seeds 42–46) × five outer folds\nFour training folds for development • one test fold reserved for evaluation'),
       (.255,.645,.46,.09,'(a)  Inner cross-validation\nRotate the held-out fold over four training folds'),
       (.745,.645,.46,.09,'(b)  Outer head training\nUse the four outer training folds'),
       (.255,.495,.46,.105,'Fit on two folds • tune epoch on one\nReinitialize and refit on three folds\nPredict the remaining inner fold'),
       (.745,.495,.46,.105,'Fit on three folds • tune epoch on one\nReinitialize and refit on four folds'),
       (.255,.33,.46,.115,'Inner out-of-fold probabilities\nSelect single, pair or unrestricted subset\nFit voting weights or logistic stacker'),
       (.745,.33,.46,.115,'Outer test images\nApply refit heads to obtain\nmember probabilities'),
       (.5,.14,.86,.11,'Apply the selected members and aggregation to outer test probabilities\nCompare final predictions with outer test labels')]
    for i,(x,y,w,h,t) in enumerate(nodes):box(ax,x,y,w,h,t,fc=['#eef3f5','#eef3f5','#e5f1f7','#f9efe6','#e5f1f7','#f9efe6','#e5f1f7','#f9efe6','#eaf0eb'][i])
    for i,j in [(0,1),(1,2),(1,3),(2,4),(3,5),(4,6),(5,7),(6,8),(7,8)]:
        x,y,w,h,_=nodes[i];u,v,w2,h2,_=nodes[j];arrow(ax,x if i!=1 else u,y-h/2,u if j!=8 else x,v+h2/2)
    ax.text(.5,.025,'Fit each standardizer on the same rows used to fit or refit the corresponding head.',ha='center',fontsize=8)
    datafile(STEM,pd.DataFrame({'stage':[n[-1].replace('\n',' / ') for n in nodes]}));save(fig,STEM)
if __name__=='__main__':make()

