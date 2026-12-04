"""Save training/validation accuracy plots and best-validation results."""
from pathlib import Path
import json


def save_validation_progress(history, output_dir):
    """Persist completed epochs and the earliest epoch with the best top-1 score."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    summary = save_best_validation_accuracy(history, root)

    # Preserve recorded values verbatim for later plotting, independent of styling.
    data = [{key: row[key] for key in (
        'epoch', 'training_accuracy_percent', 'validation_top1_accuracy_percent')}
        for row in history]
    temporary = root / 'accuracy_plot_data.json.tmp'
    temporary.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    temporary.replace(root / 'accuracy_plot_data.json')
    save_accuracy_plots(data, root.parent if root.name == 'Results' else root)
    return summary


def save_best_validation_accuracy(history, output_dir):
    """Persist best completed validation immediately, independently of plotting."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    best = max(history, key=lambda row: row['validation_top1_accuracy_percent'])
    summary = {key: best[key] for key in (
        'epoch', 'validation_top1_accuracy_percent', 'validation_top5_accuracy_percent')}
    temporary = root / 'best_validation_accuracy.json.tmp'
    temporary.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    temporary.replace(root / 'best_validation_accuracy.json')

    return summary


def plot_accuracy(data, destination, *, include_training=True):
    """Render original observations at IEEE single-column width, without smoothing."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import Bbox

    with mpl.rc_context({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                         'font.size': 8, 'axes.labelsize': 9, 'legend.fontsize': 8,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'axes.linewidth': 0.7}):
        figure = Figure(figsize=(3.5, 2.65), facecolor='white', constrained_layout=True)
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        ax.set_facecolor('white')
        epochs = [row['epoch'] for row in data]
        training = [row['training_accuracy_percent'] for row in data]
        validation = [row['validation_top1_accuracy_percent'] for row in data]
        if include_training:
            ax.plot(epochs, training, color='blue', linestyle='--', linewidth=2.2,
                    marker=None, label='Training')
        ax.plot(epochs, validation, color='red', linestyle='-', linewidth=2.2,
                marker=None, label='Validation')
        best = max(data, key=lambda row: row['validation_top1_accuracy_percent'])
        highlights = [(best, 'validation_top1_accuracy_percent', 'red')]
        if include_training:
            best_training = max(data, key=lambda row: row['training_accuracy_percent'])
            highlights.append((best_training, 'training_accuracy_percent', 'blue'))
        for row, key, color in highlights:
            ax.scatter([row['epoch']], [row[key]], color=color, marker='o', s=36, zorder=4)
        values = training + validation if include_training else validation
        low, high = min(values), max(values)
        lower, upper = low * 0.95, high * 1.05
        if lower == upper:  # All-zero results still need a non-degenerate axis.
            lower, upper = -0.05, 0.05
        ax.set(xlabel='Epoch', ylabel='Top-1 Accuracy (%)', ylim=(lower, upper))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.grid(axis='y', color='0.88', linewidth=0.5)
        ax.set_axisbelow(True)
        legend = ax.legend(loc='best', frameon=False, handlelength=2.6)
        # Place matching peak annotations in whitespace, avoiding curves,
        # the legend, highlighted points, and previously placed labels.
        placed_bounds = []
        candidates = [(x, y) for y in (.88, .72, .55, .38, .20, .08) for x in (.25, .5, .75)]
        for row, key, color in highlights:
            label = '{:.2f}% (epoch {})'.format(row[key], row['epoch'])
            annotation = ax.annotate(label, xy=(row['epoch'], row[key]),
                                     xytext=(0.5, 0.5), textcoords='axes fraction',
                                     fontsize=7, ha='center', va='center', color='0.25',
                                     bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=.95),
                                     arrowprops=dict(arrowstyle='-', color='0.6', lw=.6))
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            best_position, best_score = candidates[0], float('inf')
            for position in candidates:
                annotation.set_position(position)
                figure.canvas.draw()
                bounds = annotation.get_bbox_patch().get_window_extent(renderer).expanded(1.08, 1.2)
                score = sum(line.get_path().transformed(line.get_transform()).intersects_bbox(bounds)
                            for line in ax.lines)
                score += bounds.overlaps(legend.get_window_extent(renderer))
                score += 10 * sum(bounds.overlaps(previous) for previous in placed_bounds)
                for peak, peak_key, _ in highlights:
                    point = ax.transData.transform((peak['epoch'], peak[peak_key]))
                    score += bounds.overlaps(Bbox.from_bounds(point[0]-4, point[1]-4, 8, 8))
                if score < best_score:
                    best_position, best_score = position, score
                if score == 0:
                    break
            annotation.set_position(best_position)
            figure.canvas.draw()
            placed_bounds.append(annotation.get_bbox_patch().get_window_extent(renderer).expanded(1.08, 1.2))
        figure.savefig(destination, dpi=600, facecolor='white')
        figure.clear()


def save_accuracy_plots(data, output_dir):
    """Generate the combined training and validation accuracy plot."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    plot_accuracy(data, root / 'accuracy_plot.png')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Replot recorded accuracies without changing data.')
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    root = args.data.parent
    save_accuracy_plots(json.loads(args.data.read_text(encoding='utf-8')),
                        root.parent if root.name == 'Results' else root)
