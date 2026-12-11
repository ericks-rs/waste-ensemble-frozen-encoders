from common import *

STEM='Fig03_Prediction_Aggregation'
def make():
    source('code/evaluate.py');config()
    fig,axes=figure(1,3,height=3.3)
    operations=['Arithmetic mean','Weighted mean','Concatenate vectors\nLogistic meta-classifier']
    parameters=['','Inner OOF macro-F1\nNormalize member scores','Inner OOF probabilities\nFit multinomial logistic model']
    for i,(ax,title) in enumerate(zip(axes,METHOD)):
        panel(ax,'abc'[i],title);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        box(ax,.5,.88,.94,.15,'Three frozen image encoders\nOne fitted head per encoder')
        arrow(ax,.5,.80,.5,.73)
        box(ax,.5,.66,.94,.125,'Member probabilities\n'+r'$p_1$     $p_2$     $p_3$')
        arrow(ax,.17,.59,.17,.37)
        if i:
            box(ax,.61,.48,.74,.13,parameters[i],fc='#fbf0de',fontsize=7.6)
            arrow(ax,.61,.41,.61,.37,dash=True)
        box(ax,.5,.295,.94,.14,operations[i],fc='#e5f1f7')
        arrow(ax,.5,.22,.5,.15)
        box(ax,.5,.09,.94,.11,'Class with highest probability')
    datafile(STEM,pd.DataFrame({'method':METHOD,'aggregation':operations,'fitted_parameters':parameters}))
    save(fig,STEM)
if __name__=='__main__':make()

