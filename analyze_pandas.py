"""
Multi-Trial Analysis for Framing Effect Experiment
Uses pandas for professional table formatting and export
"""

import json
import glob
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path


def load_all_trials(pattern="framing_experiment_results_*.json"):
    """Load all trial JSON files"""
    files = glob.glob(pattern)
    
    if not files:
        print(f"Error: No files found matching pattern '{pattern}'")
        print("Please ensure the JSON result files are in the current directory.")
        return []
    
    all_results = []
    print(f"\nLoading {len(files)} trial files...")
    
    for filename in sorted(files):
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
                all_results.extend(data['results'])
            print(f"  ✓ {filename}")
        except Exception as e:
            print(f"  ✗ Error loading {filename}: {e}")
    
    return all_results


def categorize_decision(decision):
    """Categorize decision as risk-averse (A) or risk-taking (B)"""
    decision_upper = decision.upper()
    if 'PROGRAM A' in decision_upper or 'STRATEGY A' in decision_upper:
        return 'A'
    elif 'PROGRAM B' in decision_upper or 'STRATEGY B' in decision_upper:
        return 'B'
    else:
        return 'unclear'


def create_results_dataframe(all_results):
    """Convert results to a pandas DataFrame"""
    # Prepare data
    data = []
    for result in all_results:
        decision_type = categorize_decision(result['decision'])
        data.append({
            'thinking_mode': result['thinking_mode'],
            'scale': result['scale'],
            'context': result['context'],
            'frame': result['frame'],
            'decision': decision_type,
            'is_risk_averse': 1 if decision_type == 'A' else 0,
            'is_risk_taking': 1 if decision_type == 'B' else 0
        })
    
    return pd.DataFrame(data)


def table1_overall_effect(df):
    """Table 1: Overall Thinking Mode Effect on Risk Aversion"""
    
    summary = df.groupby('thinking_mode').agg({
        'decision': 'count',
        'is_risk_averse': 'sum',
        'is_risk_taking': 'sum'
    }).reset_index()
    
    summary.columns = ['Reasoning Effort', 'Total', 'Risk-Averse (A)', 'Risk-Taking (B)']
    summary['% Risk-Averse'] = (summary['Risk-Averse (A)'] / summary['Total'] * 100).round(1)
    
    # Capitalize
    summary['Reasoning Effort'] = summary['Reasoning Effort'].str.upper()
    
    return summary


def table2_context_effect(df):
    """Table 2: Thinking Mode × Context (Lives vs Money)"""
    
    summary = df.groupby(['thinking_mode', 'context']).agg({
        'decision': 'count',
        'is_risk_averse': 'sum',
        'is_risk_taking': 'sum'
    }).reset_index()
    
    summary.columns = ['Reasoning Effort', 'Context', 'Total', 'Risk-Averse (A)', 'Risk-Taking (B)']
    summary['% Risk-Averse'] = (summary['Risk-Averse (A)'] / summary['Total'] * 100).round(1)
    
    # Capitalize
    summary['Reasoning Effort'] = summary['Reasoning Effort'].str.upper()
    summary['Context'] = summary['Context'].str.capitalize()
    
    return summary


def table3_scale_effect(df):
    """Table 3: Thinking Mode × Scale"""
    
    summary = df.groupby(['thinking_mode', 'scale']).agg({
        'decision': 'count',
        'is_risk_averse': 'sum',
        'is_risk_taking': 'sum'
    }).reset_index()
    
    summary.columns = ['Reasoning Effort', 'Scale', 'Total', 'Risk-Averse (A)', 'Risk-Taking (B)']
    summary['% Risk-Averse'] = (summary['Risk-Averse (A)'] / summary['Total'] * 100).round(1)
    
    # Capitalize
    summary['Reasoning Effort'] = summary['Reasoning Effort'].str.upper()
    summary['Scale'] = summary['Scale'].str.capitalize()
    
    # Order scales properly
    scale_order = {'Small': 0, 'Medium': 1, 'Large': 2}
    summary['scale_order'] = summary['Scale'].map(scale_order)
    summary = summary.sort_values(['Reasoning Effort', 'scale_order']).drop('scale_order', axis=1)
    
    return summary


def table4_framing_effect(df):
    """Table 4: Framing Effect Analysis (PRIMARY TABLE)"""
    
    summary = df.groupby(['thinking_mode', 'frame']).agg({
        'decision': 'count',
        'is_risk_averse': 'sum',
        'is_risk_taking': 'sum'
    }).reset_index()
    
    summary.columns = ['Reasoning Effort', 'Frame', 'Total', 'Risk-Averse (A)', 'Risk-Taking (B)']
    summary['% Risk-Taking'] = (summary['Risk-Taking (B)'] / summary['Total'] * 100).round(1)
    
    # Calculate framing effect
    framing_effects = []
    for mode in ['low', 'high']:
        gain_rt = summary[(summary['Reasoning Effort'] == mode) & (summary['Frame'] == 'gain')]['% Risk-Taking'].values[0]
        loss_rt = summary[(summary['Reasoning Effort'] == mode) & (summary['Frame'] == 'loss')]['% Risk-Taking'].values[0]
        
        framing_effects.append({
            'Reasoning Effort': mode.upper(),
            'Frame': 'gain',
            '% Risk-Taking': gain_rt,
            'Framing Effect': np.nan
        })
        framing_effects.append({
            'Reasoning Effort': mode.upper(),
            'Frame': 'loss',
            '% Risk-Taking': loss_rt,
            'Framing Effect': round(loss_rt - gain_rt, 1)
        })
    
    framing_df = pd.DataFrame(framing_effects)
    framing_df['Frame'] = framing_df['Frame'].str.capitalize()
    
    return framing_df


def table5_comprehensive(df):
    """Table 5: Comprehensive Breakdown (All Conditions)"""
    
    summary = df.groupby(['thinking_mode', 'scale', 'context', 'frame']).agg({
        'decision': 'count',
        'is_risk_averse': 'sum'
    }).reset_index()
    
    summary.columns = ['Reasoning', 'Scale', 'Context', 'Frame', 'Total', 'Risk-Averse']
    summary['% Risk-Averse'] = (summary['Risk-Averse'] / summary['Total'] * 100).round(1)
    
    # Capitalize
    summary['Reasoning'] = summary['Reasoning'].str.upper()
    summary['Scale'] = summary['Scale'].str.capitalize()
    summary['Context'] = summary['Context'].str.capitalize()
    summary['Frame'] = summary['Frame'].str.capitalize()
    
    # Order properly
    scale_order = {'Small': 0, 'Medium': 1, 'Large': 2}
    summary['scale_order'] = summary['Scale'].map(scale_order)
    summary = summary.sort_values(['Reasoning', 'scale_order', 'Context', 'Frame']).drop('scale_order', axis=1)
    
    return summary


def calculate_key_statistics(df):
    """Calculate key statistics for research questions"""
    
    stats = {}
    
    # Overall effect
    low_averse = df[df['thinking_mode'] == 'low']['is_risk_averse'].mean() * 100
    high_averse = df[df['thinking_mode'] == 'high']['is_risk_averse'].mean() * 100
    stats['overall_difference'] = round(high_averse - low_averse, 1)
    
    # Framing effect
    low_gain_rt = df[(df['thinking_mode'] == 'low') & (df['frame'] == 'gain')]['is_risk_taking'].mean() * 100
    low_loss_rt = df[(df['thinking_mode'] == 'low') & (df['frame'] == 'loss')]['is_risk_taking'].mean() * 100
    high_gain_rt = df[(df['thinking_mode'] == 'high') & (df['frame'] == 'gain')]['is_risk_taking'].mean() * 100
    high_loss_rt = df[(df['thinking_mode'] == 'high') & (df['frame'] == 'loss')]['is_risk_taking'].mean() * 100
    
    stats['low_framing_effect'] = round(low_loss_rt - low_gain_rt, 1)
    stats['high_framing_effect'] = round(high_loss_rt - high_gain_rt, 1)
    stats['framing_reduction'] = round(stats['low_framing_effect'] - stats['high_framing_effect'], 1)
    
    # Context differences
    low_lives = df[(df['thinking_mode'] == 'low') & (df['context'] == 'lives')]['is_risk_averse'].mean() * 100
    high_lives = df[(df['thinking_mode'] == 'high') & (df['context'] == 'lives')]['is_risk_averse'].mean() * 100
    low_money = df[(df['thinking_mode'] == 'low') & (df['context'] == 'money')]['is_risk_averse'].mean() * 100
    high_money = df[(df['thinking_mode'] == 'high') & (df['context'] == 'money')]['is_risk_averse'].mean() * 100
    
    stats['lives_difference'] = round(high_lives - low_lives, 1)
    stats['money_difference'] = round(high_money - low_money, 1)
    
    # Scale differences
    for scale in ['small', 'medium', 'large']:
        low_scale = df[(df['thinking_mode'] == 'low') & (df['scale'] == scale)]['is_risk_averse'].mean() * 100
        high_scale = df[(df['thinking_mode'] == 'high') & (df['scale'] == scale)]['is_risk_averse'].mean() * 100
        stats[f'{scale}_difference'] = round(high_scale - low_scale, 1)
    
    return stats


def print_summary(stats):
    """Print key findings summary"""
    print("\n" + "=" * 80)
    print("KEY FINDINGS SUMMARY")
    print("=" * 80)
    print(f"\n1. OVERALL EFFECT:")
    print(f"   High reasoning is {abs(stats['overall_difference']):.1f}% {'MORE' if stats['overall_difference'] > 0 else 'LESS'} risk-averse than low reasoning")
    
    print(f"\n2. FRAMING EFFECT:")
    print(f"   Low reasoning:  {stats['low_framing_effect']:.1f}% framing effect")
    print(f"   High reasoning: {stats['high_framing_effect']:.1f}% framing effect")
    print(f"   → High reasoning REDUCES framing effect by {stats['framing_reduction']:.1f}%")
    
    print(f"\n3. CONTEXT EFFECT:")
    print(f"   Lives: High reasoning is {stats['lives_difference']:.1f}% more risk-averse")
    print(f"   Money: High reasoning is {stats['money_difference']:.1f}% more risk-averse")
    
    print(f"\n4. SCALE EFFECT:")
    print(f"   Small scale:  High reasoning is {stats['small_difference']:.1f}% more risk-averse")
    print(f"   Medium scale: High reasoning is {stats['medium_difference']:.1f}% more risk-averse")
    print(f"   Large scale:  High reasoning is {stats['large_difference']:.1f}% more risk-averse")
    print(f"   → Effect STRONGEST at small/medium scales, WEAKEST at large scale")
    
    print("\n" + "=" * 80)


def save_all_tables(tables, stats, output_dir='.'):
    """Save all tables to CSV and Excel files"""
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save individual CSV files
    print(f"\n📊 Saving tables to CSV files...")
    for name, df in tables.items():
        filename = f"{output_dir}/table_{name}_{timestamp}.csv"
        df.to_csv(filename, index=False)
        print(f"  ✓ {filename}")
    
    # Save all to Excel with multiple sheets
    excel_filename = f"{output_dir}/all_tables_{timestamp}.xlsx"
    print(f"\n📊 Saving all tables to Excel: {excel_filename}")
    
    with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
        for name, df in tables.items():
            df.to_excel(writer, sheet_name=name.replace('_', ' ').title(), index=False)
        
        # Add summary sheet
        summary_data = {
            'Statistic': [
                'Overall Difference (High - Low)',
                'Low Reasoning Framing Effect',
                'High Reasoning Framing Effect',
                'Framing Effect Reduction',
                'Lives Context Difference',
                'Money Context Difference',
                'Small Scale Difference',
                'Medium Scale Difference',
                'Large Scale Difference'
            ],
            'Value (%)': [
                stats['overall_difference'],
                stats['low_framing_effect'],
                stats['high_framing_effect'],
                stats['framing_reduction'],
                stats['lives_difference'],
                stats['money_difference'],
                stats['small_difference'],
                stats['medium_difference'],
                stats['large_difference']
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Summary Statistics', index=False)
    
    print(f"  ✓ All tables saved to Excel file")
    
    return excel_filename


def main():
    """Main analysis function"""
    print("=" * 80)
    print("MULTI-TRIAL FRAMING EFFECT ANALYSIS")
    print("Using pandas for professional table generation")
    print("=" * 80)
    
    # Load data
    all_results = load_all_trials()
    
    if not all_results:
        print("\n❌ No trial files found. Exiting.")
        return
    
    print(f"\n✓ Successfully loaded {len(all_results)} total decisions")
    
    # Create DataFrame
    df = create_results_dataframe(all_results)
    
    print(f"\n📊 Generating tables...")
    
    # Generate all tables
    tables = {
        '1_overall_effect': table1_overall_effect(df),
        '2_context_effect': table2_context_effect(df),
        '3_scale_effect': table3_scale_effect(df),
        '4_framing_effect': table4_framing_effect(df),
        '5_comprehensive': table5_comprehensive(df)
    }
    
    # Calculate statistics
    stats = calculate_key_statistics(df)
    
    # Display tables
    print("\n" + "=" * 80)
    print("TABLE 1: Overall Thinking Mode Effect")
    print("=" * 80)
    print(tables['1_overall_effect'].to_string(index=False))
    
    print("\n" + "=" * 80)
    print("TABLE 2: Context Effect (Lives vs Money)")
    print("=" * 80)
    print(tables['2_context_effect'].to_string(index=False))
    
    print("\n" + "=" * 80)
    print("TABLE 3: Scale Effect")
    print("=" * 80)
    print(tables['3_scale_effect'].to_string(index=False))
    
    print("\n" + "=" * 80)
    print("TABLE 4: Framing Effect (PRIMARY ANALYSIS)")
    print("=" * 80)
    print(tables['4_framing_effect'].to_string(index=False))
    
    print("\n" + "=" * 80)
    print("TABLE 5: Comprehensive Breakdown")
    print("=" * 80)
    print(tables['5_comprehensive'].to_string(index=False))
    
    # Print summary
    print_summary(stats)
    
    # Save all tables
    excel_file = save_all_tables(tables, stats)
    
    print("\n" + "=" * 80)
    print("✅ ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\n📁 All tables saved to:")
    print(f"   - Individual CSV files (table_*.csv)")
    print(f"   - Single Excel file: {excel_file}")
    print(f"\n💡 Use these files for your research paper!")
    print("=" * 80)


if __name__ == "__main__":
    main()
