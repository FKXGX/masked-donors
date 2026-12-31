"""Generate the vector paper and a GitHub preview. Requires Noto fonts."""
from pathlib import Path
import os
import random
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
import pypdfium2 as pdfium
from summarize import summary

folder = Path(os.environ.get("NOTO_DIR", "/usr/share/fonts/truetype/noto"))
for alias, name in [('S','Sans-Regular'),('B','Sans-Bold'),('R','Serif-Regular'),
                    ('M','SansMono-Regular')]:
    pdfmetrics.registerFont(TTFont(alias,str(folder/('Noto'+name+'.ttf'))))
ink='#152F3A'
soft='#475F68'
teal='#00776D'
blue='#405F9E'
orange='#A44E22'
light='#EAF4F1'
rule='#D6E0DE'
W,H=612,792
pdf='paper.pdf'
c=canvas.Canvas(pdf,pagesize=(W,H))
c.setTitle('Balanced donor assignment for forests with missing inputs')
c.setAuthor('Codex | AI-generated research report')
data=summary()
def label(x,y,s,size=10,font='S',color=ink,right=False):
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    (c.drawRightString if right else c.drawString)(x,H-y,str(s))
def line(x,y,r,color=rule,w=.6):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(w); c.line(x,H-y,r,H-y)
def rect(x,y,w,h,color):
    c.setFillColor(HexColor(color)); c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def para(y,s,x=49,w=514,size=10.4,leading=15.4,font='R',color=ink):
    p=Paragraph(s, ParagraphStyle('p',fontName=font,fontSize=size,leading=leading,textColor=HexColor(color)))
    h=p.wrap(w,800)[1]; p.drawOn(c,x,H-y-h)
    return y+h
def head(n,title):
    label(49,38,'MACHINE LEARNING    /    RESEARCH NOTE',8.5,'B',teal)
    label(563,38,title,8.5,'M',soft,True); line(49,50,563)
    line(49,747,563)
    label(49,764,'AI-generated working paper    /    Not peer reviewed',8.4,'S',soft)
    label(563,764,'0%d   /   05'%n,8.5,'M',soft,True)
def title(y,s):
    label(49,y,s,22,'R')
def sub(y,s):
    label(49,y,s,13,'B',teal)
    return y+9
def end(y):
    print('page',c.getPageNumber(),'ends at',round(y,1))
    assert y<743
    c.showPage()
def formula(y,s):
    rect(49,y,514,29,light)
    label(60,y+19,s,10,'M',ink)
    return y+39
def table(y,xs,headers,rows,step=21,font=9):
    rect(49,y,514,step,ink)
    for i, (x,h) in enumerate(zip(xs,headers)):
        label(x,y+.69*step,h,font-1,'B','#FFFFFF',i>0)
    y+=step
    for j,row in enumerate(rows):
        if j==len(rows)-1:
            rect(49,y,514,step,light)
        for i,(x,val) in enumerate(zip(xs,row)):
            label(x,y+.68*step,val,font,('B' if j==len(rows)-1 else ('M' if i else 'S')),ink,i>0)
        line(49,y+step,563)
        y+=step
    return y
def allocation_art(y):
    rng=random.Random(75)
    d=list(range(32)); rng.shuffle(d)
    designs=[[d[:4]]*8,[rng.sample(d,4) for _ in range(8)],[d[i:i+4] for i in range(0,32,4)]]
    for j,(design,color,name) in enumerate(zip(designs,[orange,blue,teal],['Shared','Independent','Balanced'])):
        x=49+176*j
        label(x,y,name,11,'B',color)
        for t,chosen in enumerate(design):
            for i in range(32):
                rect(x+5*i,y+11+6*t,4.1,5,color if i in chosen else '#E2E9E7')
        label(x,y+74,str(len(set(sum(design,[]))))+' distinct donors',8.8,'M',soft)
    return y+85

head(1,'01    /    OVERVIEW')
label(49,99,'Balanced donor assignment',30,'R')
label(49,136,'for forests with missing inputs',30,'R')
label(49,164,'A fixed-budget study of random forest classification on ten UCI datasets',11,'S',soft)
line(49,182,563)
y=sub(209,'Abstract')
y=para(y,'A frozen random forest can handle missing inputs by averaging predictions over several plausible completions. If every tree sees the same small sample, the trees may repeat the same sampling error. We assign disjoint sets of donors to groups of trees so that every donor contributes equally. The estimator is unbiased for a specified finite average. We derive the exact error difference from independent per-tree sampling and evaluate it without simulation noise.')
y=para(y+9,'With half the entries hidden independently, balanced assignment reduced expected squared probability error relative to that average on all ten tasks. The mean within-task reduction was 32.4%. The corresponding change in mean label Brier score was small, from 0.313296 to 0.313095. This is a result about approximating a chosen prediction, with no guarantee that the prediction itself is optimal.')
y=allocation_art(y+37)
y=para(y,'Figure 1. Each row represents one tree and each column a complete training row used as a donor. All three designs evaluate 32 pairs in this eight-tree group. Only the balanced design guarantees full coverage.',size=9.1,leading=13,font='S',color=soft)
y=sub(y+32,'Why the assignment matters')
y=para(y,'Suppose a sensor fails. We find records that look similar on the sensors still working and borrow all missing readings from one record at a time. Evaluating 96 trees on all 32 completions requires 3,072 tree traversals per query. With a budget of 384 traversals, we can give all trees the same four completions or vary those four across trees. The latter makes it possible to cover the donor pool exactly twelve times.')
y=para(y+10,'The question is whether coverage still helps once each tree already draws its own sample. The answer depends on how similarly the trees react to donors. A counterexample on page 2 shows when balancing increases error.')
end(y)

head(2,'02    /    ESTIMATOR')
title(90,'When does balance help?')
y=para(108,'Fix the trained model, input, missing coordinates and K complete donors. Let g(t,i) be the class-probability vector of tree t on the input completed from donor i. Write T for the tree count, m for the per-tree budget and q = K/m. Assume q is an integer dividing T and q &gt; 1. The target p is the mean of all TK vectors. Each estimator averages Tm vectors.')
y=sub(y+28,'Three assignments')
for text in [
'Shared (S). Draw m distinct donors uniformly and use them for all T trees.',
'Independent (I). Each tree draws a separate uniform sample of m distinct donors.',
'Balanced (B). Randomly permute the trees and split them into groups of q. Independently permute the K donors in each group and assign consecutive blocks of m to successive trees. Each tree receives a uniform subset, so all three estimators have expectation p.']:
    y=para(y,text)+6
y=sub(y+21,'Exact error identity')
y=para(y,'Use S, I and B also for expected squared Euclidean deviations from p. Center each tree’s vectors by its donor mean. Let C(t,u) be the mean dot product of the two centered vectors over the K donors, and let a = (K - m) / [m(K - 1)]. Finite-population sampling gives')
y=formula(y+9,'S = a sum(t,u) C(t,u) / T²      I = a sum(t) C(t,t) / T²')
y=para(y,'To see this, two distinct positions of a random permutation have expected centered dot product -C(t,u)/(K - 1), since every row sums to zero. Within a shared sample, m positions coincide and m(m - 1) pairs differ. For disjoint blocks all positions differ. Trees in different groups are independent. Two distinct trees share a group with probability (q - 1)/(T - 1), so their expected cross term under balance is -a C(t,u)/(T - 1). Summing gives')
y=formula(y+9,'B = (T I - S) / (T - 1)          I - B = (S - I) / (T - 1)')
y=para(y,'Thus balancing improves on independent draws exactly when the total off-diagonal covariance is positive. For a fixed grouping replace each within-group cross term by -a C(t,u)/(q - 1) and set between-group terms to zero. This also follows from permutation variance theory [1].')
y=sub(y+24,'A failure case and a label interpretation')
y=para(y,'Take two trees, two donors and one draw per tree. If their class-1 votes are (0, 1) and (1, 0), sharing always gives 0.5. Balancing gives either 0 or 1. For any one-hot label y, unbiasedness makes expected Brier score equal to ||p - y||² plus the estimator’s squared error. The cross term vanishes. No analogous identity is asserted for accuracy.')
end(y)

head(3,'03    /    EXPERIMENT')
title(90,'A test on ten classification tasks')
y=para(108,'After exploring Digits, Breast Cancer and Wine, we recorded a local evaluation plan before scoring the ten tasks below. The primary condition masks each entry with probability 0.5. The primary comparator draws independently without replacement within each tree. The experimental unit for the sign comparison is the dataset.')
y=para(y+9,'We retain the first row for each distinct feature vector, pool the two Satellite files, and use stratified 70/30 splits with seeds 11, 23, 47, 83 and 131. Shuffled train and test splits are capped at 3,000 and 500 rows. Training statistics standardize numeric inputs. Each scikit-learn forest uses 96 default trees and the split seed. The 32 nearest training rows by observed-coordinate Euclidean distance supply joint completions. Ties use training order.')
y=para(y+9,'For each held-out row we evaluate every tree on every completion offline and compute exact expected errors using page 2. We average over rows and then splits before computing each relative reduction. The last row averages tasks equally. Repeated splits can reuse observations.')
y=sub(y+27,'Table 1   /   Half of entries hidden in expectation')
rows=[]
for name,v in data['50'].items():
    rows.append([name,*([str(int(v[k])) for k in ('train','test','features','classes')] if name!='Mean' else ['-']*4),
                 *['%.3f'%(1e3*v[k]) for k in ('independent','balanced')], '%.1f%%'%v['balanced_vs_independent']])
y=table(y+4,[56,178,228,274,321,403,484,554],['Dataset','Train','Test','Cols','Class','Indep.','Balanced','Drop'],rows,20.2,9.1)
y=para(y+9,'Errors are multiplied by 1,000. Train and test sizes are per split. CMC is Contraceptive Method Choice. Red wine uses the red subset of Wine Quality, distinct from the Wine pilot.',size=9.1,leading=13,font='S',color=soft)
y=sub(y+27,'Ten positive differences, uneven in size')
y=para(y,'Across 16,030 held-out row appearances, task-level reductions ranged from 12.8% to 87.1%. Under independent fair signs the two-sided probability of ten matches is 2/1,024 = 0.00195. This descriptive comparison does not account for task selection. Removing the 137 fully hidden rows in a follow-up check gave a mean reduction of 32.0%.')
end(y)

head(4,'04    /    RESULTS')
title(90,'Sampling error and label error')
y=para(108,'Figure 2 shows the paired change in estimation error on each task. Banknote has only four features and benefits especially strongly. The 32.4% headline averages the ten percentages below. Dividing the two mean errors in Table 1 instead gives 30.6%.')
y+=30
label(49,y,'Reduction versus independent draws',11,'B',teal)
label(563,y,'50% entry masking',9,'M',soft,True)
y+=19
items=sorted([(v['balanced_vs_independent'],name) for name,v in data['50'].items() if name!='Mean'],reverse=True)
for j,(gain,name) in enumerate(items):
    yy=y+16*j
    label(49,yy+7,name,8.8,'S')
    rect(136,yy,369,8,'#EDF1F0'); rect(136,yy,369*gain/100,8,teal)
    label(562,yy+7,'%.1f%%'%gain,8.8,'M',ink,True)
y+=174
y=para(y,'Figure 2. Percent reduction in expected squared error for the 32-donor target. Each bar starts at zero and the full track represents 100%.',size=9.1,leading=13,font='S',color=soft)
y=sub(y+26,'Table 2   /   Expected Brier score against labels')
rows=[]
for name, key in [('Median fill','median'),('Mean of 32 neighbors','knn_mean'),('Shared draw','shared_brier'),('Shared stratified draw','stratified_brier'),('Independent draws','independent_brier'),('Balanced draws','balanced_brier'),('Full donor average','full')]:
    rows.append([name,*['%.6f'%data[cond]['Mean'][key] for cond in ('25','50','75','top')]])
y=table(y+3,[56,282,373,462,553],['Method','25%','50%','75%','Top quarter'],rows,18.5,8.7)
y=para(y+8,'Lower is better. The first three columns use nested independent masks. The last hides the same highest-importance quarter of features for all rows, rounding up by training impurity importance. Clean mean Brier was 0.240862. We sum squared errors over classes without halving.',size=9.1,leading=13,font='S',color=soft)
y=para(y+11,'At 50%, sharing four completions cost 0.019682 in Brier relative to the full average. Independent draws cut this penalty to 0.000655. Balancing cut it to 0.000455. The choice of target can matter much more. On Sonar, mean filling scored 0.323331 versus 0.335087 for balancing. Across tasks, mean filling lost on nine of ten.')
end(y)

head(5,'05    /    DISCUSSION')
title(90,'Practical limits and prior work')
y=sub(119,'Grouping and stratification')
y=para(y,'As a planned secondary test, we grouped trees whose centered votes agreed on 256 training probes. Each probe hides half the features in expectation and uses four uniform training donors. Greedy groups begin with the highest-dot-product pair, then add the tree with greatest total similarity. Against random grouping, mean error fell another 2.8% at 50% masking. The small gain comes with an offline preprocessing cost.')
y=para(y+8,'For the shared stratified baseline, we recursively halve the donor pool on the highest-variance coordinate of cached complete-row forest probabilities. All trees share one random donor per final stratum. After the main run, we also tested independent draws per tree within each of the four strata. Plain balance beat that stronger baseline on only five tasks. Applying balance separately inside each stratum reduced error by 16.4% on average versus independent stratified draws, winning all ten. This exploratory result needs replication. With independent strata, sum the four page 2 variances and divide by sixteen.')
y=sub(y+24,'Runtime and scope')
y=para(y,'On an Intel Core i5-11300H, balanced assignment was faster than the full average on seven tasks. The median full-to-balanced runtime ratio was 1.11, despite eightfold fewer traversals. Shared draws ran faster on all ten. Timings include search and Python array construction, using seed 11, a warm-up and seven timed test batches per method at 50%. The median independent-to-balanced ratio was 1.00. Training and offline grouping are excluded.')
y=para(y+8,'The implementation reuses one random rank schedule per batch. This correlates errors across rows but preserves each expectation. The method needs access to individual trees and stored donors. Simulated missingness, numeric treatment of categorical codes, random rather than spatial splits, and a single forest configuration limit generalization. Neither natural outages nor large-scale serving were tested.')
y=sub(y+23,'Related work and sources')
y=para(y,'Prior work covers permutation variance [1], balanced donor imputation across survey recipients [2], random imputation in survival forests [3], expected tree predictions [4] and conditional hybrid rows [5]. We test a specific allocation across trees for one query. Historical priority remains unverified.',size=9.5,leading=13.8)
refs=[
('[1] Hoeffding (1951). A combinatorial central limit theorem. Ann. Math. Statist. 22, 558-566.','https://doi.org/10.1214/aoms/1177729545'),
('[2] Hasler & Tillé (2015). Balanced k-nearest neighbor imputation. arXiv:1501.07622.','https://arxiv.org/abs/1501.07622'),
('[3] Ishwaran et al. (2008). Random survival forests. Ann. Appl. Stat. 2, 841-860.','https://doi.org/10.1214/08-AOAS169'),
('[4] Khosravi et al. (2020). Handling missing data in decision trees. arXiv:2006.16341.','https://arxiv.org/abs/2006.16341'),
('[5] Aas et al. (2021). Explaining individual predictions when features are dependent. AI 298.','https://arxiv.org/abs/1903.10464'),
('Data from the UCI Machine Learning Repository. IDs 30, 52, 94, 146, 149, 151, 159, 186, 236, 267.','https://archive.ics.uci.edu/')]
y+=13
for desc,url in refs:
    label(49,y,desc,8.6,'S',teal); c.linkURL(url,(49,H-y-3,563,H-y+9),relative=0); y+=13.4
end(y-10)
c.save()
doc=pdfium.PdfDocument(pdf)
doc[3].render(scale=2).to_pil().crop((70,319,1154,742)).save('results.png')
