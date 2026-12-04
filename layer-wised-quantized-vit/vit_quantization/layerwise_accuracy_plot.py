"""Stage accuracy and percentage-point improvement from saved validation values."""
from pathlib import Path
import uuid
from .layerwise_data import atomic_json


def save_layerwise_accuracy_progress(results_dir, observations):
    root=Path(results_dir)
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/'layerwise_validation_accuracy.json',observations)
    output=root.parent if root.name=='Results' else root
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure=Figure(figsize=(max(9,.6*len(observations)),6),facecolor='white')
    FigureCanvasAgg(figure)
    axes=figure.subplots(2,1,sharex=True)
    figure.subplots_adjust(left=.09,right=.98,bottom=.23,top=.97,hspace=.25)
    values=[row['validation_top1_accuracy_percent'] for row in observations]
    x=list(range(len(values)))
    axes[0].plot(x,values,color='tab:red',linewidth=1.8,marker='o',markersize=4)
    axes[0].set_ylabel('Validation top-1 accuracy (%)')
    low,high=min(values),max(values)
    pad=max((high-low)*.1,.5)
    axes[0].set_ylim(max(0,low-pad),min(100,high+pad))
    delta=[values[i]-values[i-1] for i in range(1,len(values))]
    axes[1].bar(x[1:],delta,color=['tab:green' if value>=0 else 'tab:red' for value in delta])
    axes[1].axhline(0,color='0.4',linewidth=.6)
    axes[1].set_ylabel('Change from previous stage (pp)')
    for i,value in enumerate(delta,1):
        axes[1].annotate(f'{value:+.2f}',(i,value),xytext=(0,3 if value>=0 else -3),
                         textcoords='offset points',ha='center',va='bottom' if value>=0 else 'top',fontsize=7)
    axes[1].margins(y=.25)
    axes[1].set_xticks(x,[row['label'] for row in observations],rotation=50,ha='right',fontsize=8)
    for ax in axes:ax.grid(axis='y',color='0.9',linewidth=.5);ax.set_axisbelow(True)
    temporary=output/(uuid.uuid4().hex+'.tmp')
    try:
        figure.savefig(temporary,format='png',dpi=150)
        temporary.replace(output/'layerwise_validation_accuracy.png')
    finally:
        temporary.unlink(missing_ok=True)
        figure.clear()
