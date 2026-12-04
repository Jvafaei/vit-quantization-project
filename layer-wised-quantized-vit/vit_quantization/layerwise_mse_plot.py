"""Batch MSE histories with independent per-block training-batch axes."""
from array import array
from pathlib import Path
import uuid

class LayerwiseMSEPlot:
    def __init__(self, depth, results_dir, include_embedding=False, include_head=False):
        self.root = Path(results_dir)
        if self.root.name == 'Results':self.root = self.root.parent
        self.labels = (['Embedding'] if include_embedding else []) + [f'Block {index+1}' for index in range(depth)] + (['Classification head (logits)'] if include_head else [])
        self.histories = [array('d') for _ in self.labels]

    def append(self, block, value):
        self.histories[block].append(value)

    def render(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.ticker import MaxNLocator
        figure = Figure(figsize=(12,max(3,2.3*((len(self.histories)+1)//2))),facecolor='white')
        FigureCanvasAgg(figure)
        grid = figure.subplots((len(self.histories)+1)//2,2,squeeze=False)
        figure.subplots_adjust(left=.09,right=.98,bottom=.06,top=.97,hspace=.65,wspace=.32)
        for index, ax in enumerate(grid.flat):
            if index >= len(self.histories):ax.set_visible(False);continue
            values = self.histories[index]
            # Zero has no logarithm: leave a gap without changing stored observations.
            plotted = [value if value > 0 else float('nan') for value in values]
            ax.set_yscale('log')
            ax.plot(range(1,len(values)+1),plotted,linewidth=1,color='tab:blue')
            ax.set_xlim(0,max(1,len(values)))
            ax.set_title(self.labels[index],fontsize=9)
            ax.set_xlabel('Training batch within block (across epochs)',fontsize=8)
            ax.set_ylabel('Batch MSE (log scale)',fontsize=8)
            ax.tick_params(labelsize=7)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
            ax.grid(axis='y',color='0.88',linewidth=.5)
        self.root.mkdir(parents=True,exist_ok=True)
        temporary = self.root/(uuid.uuid4().hex+'.tmp')
        try:
            figure.savefig(temporary,format='png',dpi=150)
            temporary.replace(self.root/'layerwise_mse.png')
        finally:
            temporary.unlink(missing_ok=True)
            figure.clear()
