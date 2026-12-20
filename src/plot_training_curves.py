"""Plot repeated training runs from history.csv files (no GPU required)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = {
    'train_acc': 'Training Accuracy',
    'val_acc': 'Validation Accuracy',
    'train_loss': 'Training Loss',
    'val_loss': 'Validation Loss',
    'lr': 'Learning Rate',
}


def load_history(path, expected_epochs):
    if not path.is_file():
        raise FileNotFoundError(f'Missing history file: {path}')
    df = pd.read_csv(path)
    required = ['epoch', *METRICS]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    df = df[required].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f'{path}: missing or non-finite values')
    df = df.sort_values('epoch')
    if not np.array_equal(df['epoch'].to_numpy(),
                          np.arange(1, expected_epochs + 1)):
        raise ValueError(f'{path}: expected epochs 1-{expected_epochs}, '
                         'each appearing exactly once')
    for col in ('train_acc', 'val_acc'):
        if not df[col].between(0, 100).all():
            raise ValueError(f'{path}: {col} outside 0-100%')
    for col in ('train_loss', 'val_loss', 'lr'):
        if (df[col] < 0).any():
            raise ValueError(f'{path}: {col} contains negative values')
    return df


def save_figure(fig, ax, title, ylabel, epochs, path):
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    if len(epochs) > 1:
        ax.set_xlim(epochs[0], epochs[-1])
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {path}')


def plot_combined(epochs, data, metric, title, output_dir):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for split, label in [('train', 'Training'), ('val', 'Validation')]:
        values = data[f'{split}_{metric}']  # rows = seeds; columns = epochs
        mean = values.mean(axis=0)
        lower = values.min(axis=0)
        upper = values.max(axis=0)
        line, = ax.plot(epochs, mean, linewidth=2, label=f'{label} mean')
        ax.fill_between(epochs, lower, upper, color=line.get_color(),
                        alpha=0.18, label=f'{label} min-max')
    name = 'Accuracy' if metric == 'acc' else 'Loss'
    ylabel = 'Accuracy (%)' if metric == 'acc' else 'Cross-entropy loss'
    save_figure(fig, ax, f'{title} Training and Validation {name}',
                ylabel, epochs, output_dir / f'combined_{metric}.png')


def plot_individual(epochs, values, seeds, metric, title, output_dir):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for seed, row in zip(seeds, values):
        ax.plot(epochs, row, linewidth=1.4, label=f'Seed {seed}')
    ylabel = ('Accuracy (%)' if metric.endswith('_acc') else
              'Cross-entropy loss' if metric.endswith('_loss') else
              'Learning rate')
    save_figure(fig, ax, f'{title} {METRICS[metric]}', ylabel,
                epochs, output_dir / f'{metric}.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'results' / 'baseline',
                        help='Directory containing experiment_seedXX folders')
    parser.add_argument('--experiment', default='B0', help='Experiment ID')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use a positive epoch count and distinct seeds')
    output_dir = args.output_dir or args.results_dir / f'{args.experiment}_training_figures'

    histories = []
    for seed in args.seeds:
        path = args.results_dir / f'{args.experiment}_seed{seed}' / 'history.csv'
        histories.append(load_history(path, args.epochs))
        print(f'Loaded seed {seed}: {len(histories[-1])} epochs')

    epochs = histories[0]['epoch'].to_numpy()
    data = {metric: np.stack([df[metric].to_numpy() for df in histories])
            for metric in METRICS}
    output_dir.mkdir(parents=True, exist_ok=True)
    title = 'Baseline' if args.experiment == 'B0' else args.experiment
    for metric in ('acc', 'loss'):
        plot_combined(epochs, data, metric, title, output_dir)
    for metric in METRICS:
        plot_individual(epochs, data[metric], args.seeds, metric, title, output_dir)

    # Save the exact values behind the combined curves for reproducibility.
    summary = {'epoch': epochs}
    for metric, values in data.items():
        summary[f'{metric}_mean'] = values.mean(axis=0)
        summary[f'{metric}_min'] = values.min(axis=0)
        summary[f'{metric}_max'] = values.max(axis=0)
    pd.DataFrame(summary).to_csv(output_dir / 'epoch_summary.csv', index=False)
    print(f'Saved: {output_dir / "epoch_summary.csv"}')
    print('Finished. No original training files were modified.')


if __name__ == '__main__':
    main()
