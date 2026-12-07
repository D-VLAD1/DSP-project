"""Plot the final training curves corresponding to Figures 6 and 7 of Verma et al."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, default=Path('artifacts/verma-weighted/history.json'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/verma-weighted/training.png'))
    args = parser.parse_args()
    history = json.loads(args.history.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
    for row, (name, color) in enumerate([('lstm', '#135a85'), ('ann', '#08785f')]):
        for col, metric in enumerate(['loss', 'accuracy']):
            ax = axes[row, col]
            values = history[name][metric]
            ax.plot(range(1, len(values)+1), values, color=color, lw=2.2, marker='o', ms=3)
            ax.set_title(f'{name.upper()}   /   Training {metric}', loc='left', weight='bold')
            ax.set_xlabel('Epoch')
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            ax.grid(axis='y', alpha=.22)
            ax.spines[['right', 'top']].set_visible(False)
            if col:
                ax.set_ylim(0, 1.04)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.set_ylim(bottom=0)
                ax.set_ylabel('Binary cross-entropy')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
