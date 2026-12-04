"""Incremental batch-wise shared LayerNorm scale and exponent plots."""
from array import array
import json
import math
from pathlib import Path
import re
import uuid

from .monitor_snapshot import capture_quantizer_values
from .history_buffer import BufferedHistoryWriter


class LayerNormProgress:
    """Keep CPU scalar history only; never retain activations or gradient graphs."""
    def __init__(self, model, results_dir, channel_index=9, allow_uninitialized=False):
        self.results_dir = Path(results_dir)
        self.root = self.results_dir.parent if self.results_dir.name == 'Results' else self.results_dir
        self.channel_index = channel_index
        self.allow_uninitialized = allow_uninitialized
        self.modules = []
        for path, module in model.named_modules():
            match = re.search(r'(?:^|\.)blocks\.(\d+)\.(?:block\.)?norm([12])$', path)
            if match and getattr(module, 'quantization_scheme', None) == 'shared-scale-power-of-two':
                self.modules.append((int(match[1]), int(match[2]), path, module))
        self.modules.sort(key=lambda entry: entry[:2])
        self.activation_modules = []
        for path, module in model.named_modules():
            match = re.search(r'(?:^|\.)blocks\.(\d+)\.', path)
            kind = {'SoftmaxOutputRequantizer': 'softmax', 'GeluOutputRequantWrapper': 'gelu'}.get(type(module).__name__)
            if match and kind and getattr(module, 'enabled', False):
                self.activation_modules.append((kind, int(match[1]), path, module))
        self.activation_modules.sort(key=lambda entry: entry[:3])
        self.activation_histories = {}
        self.plot_histories = []
        self.steps = array('d')
        self.scales = [array('d') for _ in self.modules]
        self.exponents = [array('d') for _ in self.modules]
        self.thetas = [array('d') for _ in self.modules]
        self.figures = []
        self.stream = None
        if not self.modules and not self.activation_modules:
            return
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.stream = BufferedHistoryWriter((self.results_dir / 'layernorm_quantization_history.jsonl').open('w', encoding='utf-8'))
        metadata = dict(type='metadata', channel_index=channel_index, channel_number=channel_index+1,
                        sampling='after optimizer step and parameter projection, every training batch',
                        modules=[dict(block=block, layernorm=norm, path=path) for block,norm,path,_ in self.modules])
        metadata['activation_modules'] = [dict(kind=kind, block=block, path=path) for kind,block,path,_ in self.activation_modules]
        self.stream.write(json.dumps(metadata)+'\n')
        self.stream.flush()

    def _create_figures(self):
        import matplotlib as mpl
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.ticker import MaxNLocator
        colors = mpl.colormaps['turbo']
        count = len(self.modules)
        if self.modules:
            # One row per transformer block: LN1 left, LN2 right.
            blocks = sorted({entry[0] for entry in self.modules})
            figure = Figure(figsize=(12, max(3, 2.1*len(blocks))), facecolor='white')
            FigureCanvasAgg(figure)
            grid = figure.subplots(len(blocks), 2, squeeze=False, sharex=False)
            figure.subplots_adjust(left=.09, right=.98, bottom=.06, top=.97, hspace=.65, wspace=.32)
            axes, lines = [], []
            active = set()
            for index, (block, norm, _, _) in enumerate(self.modules):
                ax = grid[blocks.index(block), norm-1]
                active.add(ax)
                line, = ax.plot([], [], color=colors(index/max(count-1,1)), linewidth=1.4)
                ax.set_title(f'Block {block+1} / LN{norm}', fontsize=9)
                ax.set_ylabel('Common scale', fontsize=8)
                ax.tick_params(labelsize=7)
                ax.ticklabel_format(axis='y', style='sci', scilimits=(-3,3), useOffset=False)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
                ax.grid(axis='y', color='0.88', linewidth=.5)
                axes.append(ax); lines.append(line)
            for ax in grid.flat:
                if ax not in active:
                    ax.set_visible(False)
            for ax in grid[-1]:
                ax.set_xlabel('Training batch within layer (across epochs)', fontsize=8)
            self.figures.append((figure, axes, lines, 'layernorm_common_scaling_factors.png'))
    
            self.plot_histories.append(self.scales)
            figure = Figure(figsize=(12, max(3, 2.3*len(blocks))), facecolor='white')
            FigureCanvasAgg(figure)
            grid = figure.subplots(len(blocks), 2, squeeze=False, sharex=False)
            figure.subplots_adjust(left=.09, right=.98, bottom=.06, top=.97, hspace=.65, wspace=.32)
            axes, lines, histories = [], [], []
            for index, (block, norm, _, _) in enumerate(self.modules):
                ax = grid[blocks.index(block), norm-1]
                exponent_line, = ax.plot([], [], color='tab:blue', linewidth=1.4,
                                         drawstyle='steps-post', label='Rounded exponent')
                theta_line, = ax.plot([], [], color='tab:orange', linestyle='--',
                                      linewidth=1.4, label='Theta (before rounding)')
                lines.extend((exponent_line, theta_line))
                histories.extend((self.exponents[index], self.thetas[index]))
                ax.set_title(f'Block {block+1} / LN{norm} / channel {self.channel_index+1}', fontsize=9)
                ax.set_ylabel('Exponent / theta', fontsize=8)
                ax.tick_params(labelsize=7)
                ax.ticklabel_format(axis='y', useOffset=False)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
                ax.grid(axis='y', color='0.88', linewidth=.5)
                ax.legend(fontsize=7, frameon=False)
                axes.append(ax)
            for ax in grid.flat:
                if ax not in axes:
                    ax.set_visible(False)
            for ax in grid[-1]:
                ax.set_xlabel('Training batch within layer (across epochs)', fontsize=8)
            self.figures.append((figure, axes, lines, 'layernorm_channel_10_exponents.png'))
            self.plot_histories.append(histories)

        for kind in ('softmax', 'gelu'):
            entries = [entry for entry in self.activation_modules if entry[0] == kind]
            if not entries:
                continue
            if kind == 'softmax':
                rows = len(entries)
                columns = max(len(self.activation_histories[path]) for _, _, path, _ in entries)
            else:
                rows, columns = (len(entries)+2)//3, 3
            figure = Figure(figsize=(max(6, 4*columns), max(3, 2.2*rows)), facecolor='white')
            FigureCanvasAgg(figure)
            grid = figure.subplots(rows, columns, squeeze=False)
            figure.subplots_adjust(left=.08, right=.98, bottom=.06, top=.97, hspace=.65, wspace=.4)
            axes, lines, histories = [], [], []
            for row, (_, block, path, _) in enumerate(entries):
                series = self.activation_histories[path]
                for index, history in enumerate(series):
                    ax = grid[row, index] if kind == 'softmax' else list(grid.flat)[row]
                    line, = ax.plot([], [], linewidth=1.4,
                                    color=colors(index/max(columns-1, 1)))
                    lines.append(line); histories.append(history)
                    title = f'Block {block+1} / softmax / head {index+1}' if kind == 'softmax' else f'Block {block+1} / GELU'
                    ax.set_title(title, fontsize=9)
                    ax.set_ylabel('Scale', fontsize=8)
                    ax.set_xlabel('Training batch within layer (across epochs)', fontsize=8)
                    ax.tick_params(labelsize=7)
                    ax.ticklabel_format(axis='y', style='sci', scilimits=(-3,3), useOffset=False)
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                    ax.grid(axis='y', color='0.88', linewidth=.5)
                    axes.append(ax)
            for ax in grid.flat:
                if ax not in axes:
                    ax.set_visible(False)
            self.figures.append((figure, axes, lines, f'{kind}_common_scaling_factors.png'))
            self.plot_histories.append(histories)

    def _render(self):
        for (figure, axes, lines, filename), histories in zip(self.figures, self.plot_histories):
            for line, history in zip(lines, histories):
                observed = [value for value in history if math.isfinite(value)]
                line.set_data(range(1,len(observed)+1), observed)
                line.set_marker('.' if len(self.steps) == 1 else 'None')
                line.set_markersize(4)
            for ax in axes:
                ax.relim(); ax.autoscale_view()
                values = [float(value) for line in ax.lines for value in line.get_ydata() if math.isfinite(value)]
                if values:
                    low, high = min(values), max(values)
                    span = high-low
                    padding = .1*span if span else max(abs(low)*1e-6, 1e-12)
                    ax.set_ylim(low-padding, high+padding)
            for ax in axes:
                count=max((len(line.get_xdata()) for line in ax.lines),default=0)
                ax.set_xlim(0,max(1,count))
                ax.tick_params(axis='x',labelbottom=True)
            temporary = self.root / (filename+'.'+uuid.uuid4().hex+'.tmp')
            try:
                figure.savefig(temporary, format='png', dpi=150, facecolor='white')
                temporary.replace(self.root / filename)
            finally:
                temporary.unlink(missing_ok=True)

    def update(self, epoch, batch, stage=None, render=True):
        if not self.modules and not self.activation_modules:
            return
        values, exponents, thetas, activation_scales, sizes = capture_quantizer_values(
            self.modules, self.activation_modules, self.channel_index, self.allow_uninitialized, stage)
        for path, observed in activation_scales.items():
            if path not in self.activation_histories:
                self.activation_histories[path] = [array('d', [float('nan')]*len(self.steps)) for _ in range(sizes[path])]
            histories = self.activation_histories[path]
            if observed is not None and len(histories) != len(observed):
                if any(any(math.isfinite(x) for x in history) for history in histories):
                    raise ValueError(f'{path}: scale shape changed after initialization')
                self.activation_histories[path] = [array('d', [float('nan')]*len(self.steps)) for _ in observed]
                self._reset_figures()
            for index, history in enumerate(self.activation_histories[path]):
                history.append(observed[index] if observed is not None else float('nan'))
        step = len(self.steps)+1
        self.stream.write(json.dumps(dict(type='batch', global_batch=step, epoch=epoch, batch=batch,
                                          common_scales=values, channel_exponents=exponents, channel_thetas=thetas, activation_scales=activation_scales, stage=stage))+'\n')
        self.steps.append(step)
        for history, value in zip(self.scales, values):
            history.append(float('nan') if value is None else value)
        for history, value in zip(self.exponents, exponents):
            history.append(float('nan') if value is None else value)
        for history, value in zip(self.thetas, thetas):
            history.append(float('nan') if value is None else value)
        if render:
            self.render()

    def render(self):
        """Refresh PNGs independently of per-batch observation collection."""
        if not self.steps:
            return
        if not self.figures:
            self._create_figures()
        self._render()

    def _reset_figures(self):
        for figure, *_ in self.figures:
            figure.clear()
        self.figures.clear()
        self.plot_histories.clear()

    def flush(self):
        if self.stream is not None:self.stream.flush()

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        for figure, *_ in self.figures:
            figure.clear()
        self.figures.clear()


def replot_history(path):
    """Rebuild plots from saved observations without changing the history file."""
    path = Path(path)
    tracker = LayerNormProgress.__new__(LayerNormProgress)
    tracker.results_dir = path.parent
    tracker.root = path.parent.parent if path.parent.name == 'Results' else path.parent
    tracker.stream = None
    tracker.figures = []
    tracker.steps = array('d')
    tracker.plot_histories = []
    tracker.activation_histories = {}
    with path.open(encoding='utf-8') as stream:
        metadata = json.loads(next(stream))
        tracker.channel_index = metadata['channel_index']
        tracker.modules = [(entry['block'], entry['layernorm'], entry['path'], None)
                           for entry in metadata['modules']]
        tracker.activation_modules = [(entry['kind'], entry['block'], entry['path'], None) for entry in metadata.get('activation_modules', [])]
        tracker.thetas = [array('d') for _ in tracker.modules]
        tracker.scales = [array('d') for _ in tracker.modules]
        tracker.exponents = [array('d') for _ in tracker.modules]
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith('\n'):
                    break  # Writer may be appending the last record.
                raise
            if row.get('type') != 'batch':
                continue
            tracker.steps.append(row['global_batch'])
            for history, value in zip(tracker.thetas, row.get('channel_thetas', [None]*len(tracker.modules))):
                history.append(float('nan') if value is None else value)
            for _, _, module_path, _ in tracker.activation_modules:
                values = row.get('activation_scales', {}).get(module_path)
                if values is not None and module_path not in tracker.activation_histories:
                    tracker.activation_histories[module_path] = [array('d', [float('nan')]*(len(tracker.steps)-1)) for _ in values]
                for index, history in enumerate(tracker.activation_histories.get(module_path, [])):
                    history.append(values[index] if values is not None else float('nan'))
            for history, value in zip(tracker.scales, row['common_scales']):
                history.append(float('nan') if value is None else value)
            for history, value in zip(tracker.exponents, row['channel_exponents']):
                history.append(float('nan') if value is None else value)
    try:
        for _, _, module_path, _ in tracker.activation_modules:
            tracker.activation_histories.setdefault(module_path, [array('d', [float('nan')]*len(tracker.steps))])
        if tracker.steps and (tracker.modules or tracker.activation_modules):
            tracker._create_figures()
            tracker._render()
    finally:
        tracker.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Replot recorded LayerNorm scales and exponents.')
    parser.add_argument('history', type=Path)
    replot_history(parser.parse_args().history)
