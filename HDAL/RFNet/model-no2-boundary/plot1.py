import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def plot_heatmap(csv_file='all_15_results.csv'):
    df = pd.read_csv(csv_file)

    df.set_index('Scenario', inplace=True)

    dice_data = df[['Dice_WT', 'Dice_TC', 'Dice_ET', 'Dice_Avg']]

    plt.figure(figsize=(10, 8))
    sns.set(font_scale=1.1)

    sns.heatmap(dice_data, annot=True, fmt='.3f', cmap='RdYlGn',
                vmin=0.5, vmax=0.9, linewidths=.5)

    plt.title('Dice Scores across 15 Modality Scenarios')
    plt.ylabel('')
    plt.tight_layout()

    plt.savefig('15_scenarios_heatmap.png', dpi=300)
    print("✅ Heatmap saved as 15_scenarios_heatmap.png")
    plt.show()


if __name__ == '__main__':
    plot_heatmap()
