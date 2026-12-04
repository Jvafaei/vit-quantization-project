"""Generate three horizontal diagrams of the active DeiT Tiny path."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ROOT=Path(__file__).resolve().parent
COLORS={'q':'#dbeafe','f':'#ffedd5','o':'#ffffff','a':'#dcfce7'}
def draw(name,title,items,extra,notes):
 n=len(items);width=n*2.7
 fig,ax=plt.subplots(figsize=(width,6))
 ax.set(xlim=(-.3,width),ylim=(-.7,5.3));ax.axis('off');fig.patch.set_facecolor('#f8fafc')
 ax.text(0,4.8,title,fontsize=20,weight='bold')
 ax.text(0,4.35,'Blue: quantization wrapper   Orange: selected nonlinear function   Green: addition   Dashed: scale dependency',fontsize=11)
 def node(x,y,text,kind):
  ax.add_patch(FancyBboxPatch((x,y),2.15,1.05,boxstyle='round,pad=.06',facecolor=COLORS[kind],edgecolor='#64748b'))
  ax.text(x+1.075,y+.525,text,ha='center',va='center',fontsize=10,linespacing=1.3)
 for i,(text,kind) in enumerate(items):node(i*2.7,1.6,text,kind)
 for i in range(n-1):ax.add_patch(FancyArrowPatch((i*2.7+2.15,2.125),((i+1)*2.7,2.125),arrowstyle='-|>',mutation_scale=13,color='#334155'))
 for a,b,label,level,dashed in extra:
  x=a*2.7+1.075;X=b*2.7+1.075
  ax.plot([x,x,X],[2.65,level,level],color='#64748b',linestyle='--' if dashed else '-')
  ax.add_patch(FancyArrowPatch((X,level),(X,2.65),arrowstyle='-|>',mutation_scale=13,color='#64748b',linestyle='--' if dashed else '-'))
  ax.text((x+X)/2,level+.1,label,ha='center',fontsize=10,color='#475569')
 if name.startswith('01'):
  for i,text in [(5,'CLS token quantizer'),(6,'Position embedding\nquantizer')]:
   node(i*2.7,0,text,'q')
   ax.add_patch(FancyArrowPatch((i*2.7+1.075,1.05),(i*2.7+1.075,1.6),arrowstyle='-|>',mutation_scale=13))
  ax.text(3*2.7,-.35,'CLS and position quantizer scales derive from embedding output scale.',fontsize=10)
 ax.text(0,-.65,notes,fontsize=10,color='#475569')
 for ext in ['png','svg','pdf']:fig.savefig(ROOT/(name+'.'+ext),dpi=170,bbox_inches='tight',facecolor=fig.get_facecolor())
 plt.close(fig)

draw('01_model_forward_path','1. DeiT Tiny: complete model path',[
 ('Input image','o'),('Input quantizer','q'),('Patch Conv2D\nQuantized weights + bias','q'),('Embedding output\nrequantizer','q'),('Flatten + transpose','o'),('Prepend CLS token','o'),('Add position embeddings','a'),('Transformer blocks x12\nSee diagram 2','o'),('Final LN input quantizer','q'),('Selected final LayerNorm','f'),('Final LN output quantizer','q'),('Select CLS token','o'),('Classifier linear\nQuantized weights + bias','q'),('Logits','o')],[(10,12,'Classifier input scale',3.6,True)],'Inactive identity and zero-probability dropout modules omitted. Simulated quantization reconstructs floating-point tensors.')

draw('02_transformer_block','2. Transformer block: attention and MLP residual branches',[
 ('Block input','o'),('LN1 input clipper\nInherited scale s1','q'),('Selected LayerNorm 1','f'),('LN1 output quantizer','q'),('Multi-head attention\nSee diagram 3','o'),('Residual addition 1','a'),('LN2 input quantizer\nResidual scale s2','q'),('Selected LayerNorm 2','f'),('LN2 output quantizer','q'),('FC1 linear: 192 to 768\nQuantized weights + bias','q'),('FC1 output quantizer','q'),('Selected GELU','f'),('GELU output quantizer','q'),('FC2 linear: 768 to 192\nQuantized weights + bias','q'),('FC2 output requantizer\nUses s2','q'),('Residual addition 2','a'),('Block output','o')],[(1,5,'Quantized residual',3.2,False),(6,15,'Quantized residual',3.8,False),(6,14,'Scale s2',3.2,True)],'Repeated 12 times. Residual additions have no dedicated output quantizer. Bias scales derive from activation and weight scales.')

draw('03_multihead_attention','3. Multi-head attention: projections, scores, softmax and values',[
 ('LN1 output','o'),('Packed QKV linear\nSeparate Wq / Wk / Wv\nweight + bias quantizers','q'),('Q / K / V quantizers\nIndependent scales','q'),('Reshape into 3 heads\n64 features per head','o'),('Scale Q by 1/sqrt(64)','o'),('Attention scores\nQ x transpose(K)','o'),('QK score quantizer','q'),('Selected softmax','f'),('Softmax output quantizer','q'),('Attention probabilities x V\nPer-head result','o'),('Transpose +\nconcatenate heads','o'),('Attention-value quantizer\nAfter concatenation','q'),('Wo linear projection\nQuantized weights + bias','q'),('Wo output requantizer\nUses LN1 input scale s1','q'),('Attention output','o')],[(3,5,'K bypasses Q scaling',3.1,False),(3,9,'V bypass',3.85,False),(6,7,'Input scale',3.1,True)],'Per-tensor attention-value scaling shares one scale across all heads. No mask is supplied in standard DeiT image classification.')
