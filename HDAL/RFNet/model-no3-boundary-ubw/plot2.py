import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_brats_metrics():
    data = {
        'Scenario': ['Full Modalities', 'Missing T2', 'Missing T1ce', 'Missing FLAIR', 'Missing F+T2'],
        'Dice_WT': [0.912, 0.885, 0.898, 0.820, 0.780],
        'Dice_TC': [0.856, 0.840, 0.650, 0.835, 0.810],
        'Dice_ET': [0.795, 0.780, 0.420, 0.770, 0.750],
        'HD95_WT': [4.5, 6.2, 5.1, 12.5, 15.8]
    }
    df = pd.DataFrame(data)

    plt.style.use('seaborn-v0_8-muted')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    x = np.arange(len(df['Scenario']))
    width = 0.25

    ax1.bar(x - width, df['Dice_WT'], width, label='Whole Tumor (WT)', color='#2ecc71', alpha=0.8)
    ax1.bar(x, df['Dice_TC'], width, label='Tumor Core (TC)', color='#3498db', alpha=0.8)
    ax1.bar(x + width, df['Dice_ET'], width, label='Enhancing Tumor (ET)', color='#e74c3c', alpha=0.8)

    ax1.set_ylabel('Dice Coefficient')
    ax1.set_title('Segmentation Accuracy (Dice Score) per Scenario', fontsize=14, pad=15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df['Scenario'], rotation=15)
    ax1.set_ylim(0, 1.1)
    ax1.legend(loc='lower left')
    ax1.grid(axis='y', linestyle='--', alpha=0.6)

    ax2.plot(df['Scenario'], df['HD95_WT'], marker='o', color='#9b59b6', linewidth=3, markersize=8, label='HD95 (WT)')

    ax2.set_ylabel('HD95 (mm)')
    ax2.set_title('Boundary Distance Error (HD95)', fontsize=14, pad=15)
    ax2.set_xticks(range(len(df['Scenario'])))
    ax2.set_xticklabels(df['Scenario'], rotation=15)
    ax2.fill_between(df['Scenario'], df['HD95_WT'], color='#9b59b6', alpha=0.1)
    ax2.grid(axis='y', linestyle='--', alpha=0.6)

    for i, val in enumerate(df['HD95_WT']):
        ax2.text(i, val + 0.5, f'{val}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig('metrics_visualization.png', dpi=300)
    print("Numerical results visualization saved as 'metrics_visualization.png'")
    plt.show()


if __name__ == "__main__":
    plot_brats_metrics()
