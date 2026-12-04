import re
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

log_content = """
在此处粘贴你的真实测试日志
例如：
2026-02-11 05:40:00 t2
Subject 1/xxx ...
Average scores: whole: 0.8521, core: 0.7543, enhancing: 0.7891
2026-02-11 05:41:00 t1c
Average scores: whole: 0.8200, core: 0.7100, enhancing: 0.7500
"""



def parse_and_plot(log_text):

    data = []

    lines = log_text.strip().split('\n')
    current_mask = "Unknown"

    mask_names = ['t2', 't1c', 't1', 'flair', 't1cet2', 't1cet1', 'flairt1', 't1t2',
                  'flairt2', 'flairt1ce', 'flairt1cet1', 'flairt1t2', 'flairt1cet2',
                  't1cet1t2', 'flairt1cet1t2', 'Full']

    for line in lines:
        line = line.strip()

        if line in mask_names:
            current_mask = line
            continue

        if "Average scores" in line:
            try:
                whole = float(re.search(r'whole:\s*(\d+\.\d+)', line).group(1))
                core = float(re.search(r'core:\s*(\d+\.\d+)', line).group(1))
                enhancing = float(re.search(r'enhancing:\s*(\d+\.\d+)', line).group(1))

                data.append({
                    'Mask': current_mask,
                    'Whole Tumor': whole,
                    'Tumor Core': core,
                    'Enhancing Tumor': enhancing
                })
            except Exception as e:
                print(f"解析行失败: {line} -> {e}")

    if not data:
        print("错误：未在日志中找到 'Average scores' 数据。请确认测试是否运行完成。")
        return

    df = pd.DataFrame(data)

    if df['Mask'].iloc[0] == "Unknown":
        df['Mask'] = [f"Case {i + 1}" for i in range(len(df))]

    plt.figure(figsize=(14, 7))

    bar_width = 0.25
    x = np.arange(len(df))

    plt.bar(x - bar_width, df['Whole Tumor'], width=bar_width, label='Whole Tumor', color='#1f77b4', alpha=0.8)
    plt.bar(x, df['Tumor Core'], width=bar_width, label='Tumor Core', color='#ff7f0e', alpha=0.8)
    plt.bar(x + bar_width, df['Enhancing Tumor'], width=bar_width, label='Enhancing Tumor', color='#2ca02c', alpha=0.8)

    plt.xlabel('Missing Modality Scenarios (Masks)', fontsize=12)
    plt.ylabel('Dice Score', fontsize=12)
    plt.title('Test Results: Dice Scores per Modality Mask', fontsize=15)
    plt.xticks(x, df['Mask'], rotation=45)
    plt.ylim(0, 1.05)                     
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    for i in x:
        plt.text(i - bar_width, df['Whole Tumor'][i] + 0.01, f"{df['Whole Tumor'][i]:.2f}", ha='center', fontsize=8)
        plt.text(i, df['Tumor Core'][i] + 0.01, f"{df['Tumor Core'][i]:.2f}", ha='center', fontsize=8)
        plt.text(i + bar_width, df['Enhancing Tumor'][i] + 0.01, f"{df['Enhancing Tumor'][i]:.2f}", ha='center',
                 fontsize=8)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    if len(log_content.strip()) > 50:              
        parse_and_plot(log_content)
    else:
        print("请在 log_content 变量中粘贴你的测试日志！")
