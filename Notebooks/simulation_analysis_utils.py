import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

# Mode to color mapping
mode_mapping = {
        'No Action': 'grey',
        'WOS': 'lightblue',
        'JV': 'orange',
        'JV_Opt': 'peru',
        'Growth': 'deepskyblue',
        'Exit': 'pink'}

comp_mode_mapping = {'first_entrant': 'mediumseagreen',
                     'follower': 'goldenrod',
                     'sim_entry': 'indianred',
                    'No Action': 'grey',
                    'Non-FDI': 'grey'}

country_feature_mapping = {}
comp_feature_mapping = {}
context_mapping = {}
feature_names = {}

country_feature_mapping['TCT'] = [
    'presence',
    'presence_duration',
    'competitor_presence',
    'commitment',
    'current_market_potential',
    'distance',
    'govern_infra',
    'LoF',
    'app_local_experience',
    'curr_avail_partn_count',
    'curr_avail_partn_count_ratio',
    'current_market_size_rank',
    'govern_qual_rank',
    'distance_rank',
    'previous_profit'
]

comp_feature_mapping['TCT'] = [
    'presence',
    'presence_duration',
    'competitor_presence',
    'commitment',
    'current_market_potential',
    'distance',
    'govern_infra',
    'LoF',
    'app_local_experience',
    'curr_avail_partn_count',
    'curr_avail_partn_count_ratio',
    'current_market_size_rank',
    'govern_qual_rank',
    'distance_rank',
    'flag']

context_mapping['TCT'] = [
    'num_countries',
    'num_agents',
    'curr_year',
    'num_years',
    'curr_year_relative',
    'remaining_game_squared',
    'peak_y_in_ib',
    'fma',
    'WOS_cost',
    'JV_cost',
    'sigma',
    'saving_rate',
    'exp_int_uncert_power',
    'exp_comp_power',
    'local_global_exch_fact',
    'LoF_strength',
    'LoF_decay',
    'comp_int',
    'brand_power',
    'brand_degradation',
    'partner_scaling_factor',
    'loc_partn_int_uncert_power',
    'JV_local_mitigation',
    'int_uncert_power',
    'partner_scaling_factor_x_loc_partn_int_uncert_power',
    'exp',
    'mean_LoF_size',
    'brand_value',
    'available_cash_scaled',
    'WOS_affordable_flag',
    'JV_affordable_flag',
    'exp_x_int_uncert_power',
    'comp_int_x_brand_power_x_brand_value',
    'comp_int_x_brand_power_x_brand_value_x_degradation',
    'mean_LoF_x_JV_local_mitg',
    'wealth_share'
]

feature_names['TCT'] = (
        [f"cntry_{x}" for x in country_feature_mapping['TCT']] +
        [f"cntxt_{x}" for x in context_mapping['TCT']] +
        [f"comp_{x}" for x in comp_feature_mapping['TCT']]
        + ["playhist_features"]
)

country_feature_mapping['ROT'] = [
    'presence',
    'presence_duration',
    'competitor_presence',
    'commitment',
    'current_market_size',
    'distance',
    'govern_qual',
    'LoF',
    'app_local_experience',
    'curr_avail_partn_count',
    'curr_avail_partn_count_ratio',
    'current_market_size_rank',
    'govern_qual_rank',
    'distance_rank',
    'option_premium',
    'option_premium_annual',
    'previous_profit',
    'option_expiry_t'
]

comp_feature_mapping['ROT'] = [
    'presence',
    'presence_duration',
    'competitor_presence',
    'commitment',
    'current_market_size',
    'distance',
    'govern_qual',
    'LoF',
    'app_local_experience',
    'curr_avail_partn_count',
    'curr_avail_partn_count_ratio',
    'current_market_size_rank',
    'govern_qual_rank',
    'distance_rank',
    'option_premium',
    'option_premium_annual',
    'flag'
]

context_mapping['ROT'] = [
    'num_countries',
    'num_agents',
    'curr_round',
    'curr_year',
    'curr_sub_round',
    'num_rounds',
    'num_years',
    'num_sub_rounds',
    'curr_round_relaive',
    'curr_year_relative',
    'curr_sub_round_relative',
    'remaining_game_squared',
    'peak_y_in_ib',
    'fma',
    'WOS_cost',
    'JV_cost',
    'sigma',
    'saving_rate',
    'exp_int_uncert_power',
    'exp_comp_power',
    'local_global_exch_fact',
    'LoF_strength',
    'LoF_decay',
    'comp_int',
    'brand_power',
    'brand_degradation',
    'partner_scaling_factor',
    'loc_partn_int_uncert_power',
    'JV_local_mitigation',
    'int_uncert_power',
    'partner_scaling_factor_x_loc_partn_int_uncert_power',
    'option_premium_base',
    'option_duration',
    'exp',
    'mean_LoF_size',
    'brand_value',
    'available_cash_scaled',
    'WOS_affordable_flag',
    'JV_affordable_flag',
    'exp_x_int_uncert_power',
    'comp_int_x_brand_power_x_brand_value',
    'comp_int_x_brand_power_x_brand_value_x_degradation',
    'mean_LoF_x_JV_local_mitg',
    'wealth_share'
                  ]

feature_names['ROT'] = (
        [f"cntry_{x}" for x in country_feature_mapping['ROT']] +
        [f"cntxt_{x}" for x in context_mapping['ROT']] +
        [f"comp_{x}" for x in comp_feature_mapping['ROT']]
        + ["playhist_features"]
)


# Function to check quintiles and adjust labels if duplicate edges occur
def qcut_with_smart_labels(series, q=5):
    # Calculate edges
    ranges = series.quantile(np.linspace(0, 1, q + 1)).values

    labels = []
    previous_equal = False

    # Iterate through edges
    for i in range(1, len(ranges)):
        # If  edge is duplicate and first append, but keep track
        if (ranges[i] == ranges[i - 1]) and (i == 1):
            labels.append(f'Q{i}')
            previous_equal = True

        # If edge is duplicate attach to previous label
        elif ranges[i] == ranges[i - 1]:
            labels[-1] = labels[-1] + f' + Q{i}'

        # If edge is not duplicate, but unhandled previous duplicate, attach to previous label
        elif (ranges[i] != ranges[i - 1]) and previous_equal:
            labels[-1] = labels[-1] + f' + Q{i}'
            previous_equal = False

        # Otherwise just attach label
        else:
            labels.append(f'Q{i}')

    # Calculate quintiles, with the adjusted labels
    buckets = pd.qcut(series, q=q, duplicates='drop', labels=labels)

    # Return bucket series
    return buckets

def find_limits(data, performance_metric, params, step: float = 0.1):
    subset = data.copy()
    best_min = 1
    best_max = 1

    for parameter in params:
        # Define bucket
        if subset[parameter].nunique() > 5:
            num_bins = min(subset[parameter].nunique(), 5)
            subset['bucket'] = qcut_with_smart_labels(subset[parameter], num_bins)
        else:
            subset['bucket'] = subset[parameter]

        # Compute mean performance per bucket
        bucket_means = subset.groupby('bucket', observed=False)[performance_metric].mean().sort_index()

        best_min = np.minimum(best_min, bucket_means.min())
        best_max = np.maximum(best_max, bucket_means.max())

    # Apply padding
    best_min = np.floor(best_min / step) * step - step
    best_max = np.ceil(best_max / step) * step + step

    return best_min, best_max

def create_total_mode_charts(data, sel_modes, location: str = None):
    # Create folder if not existing
    if location is not None:
        if not os.path.exists(location):
            os.makedirs(location)

    # Copy and bucket
    subset = data.copy()
    subset = subset[subset['mode'].isin(sel_modes)]

    # Compute counts per bucket and mode
    bucket_counts = subset.groupby(['mode'], observed=False)['env_id'].count()

    # Normalize to get shares (single-row DataFrame)
    bucket_shares = bucket_counts.div(bucket_counts.sum()).to_frame().T
    bucket_shares = bucket_shares[sel_modes]  # enforce consistent order

    # Plotting
    plt.figure(figsize=(6, 6))
    ax = bucket_shares.plot(
        kind='bar',
        stacked=True,
        width=0.6,
        color=[mode_mapping[val] for val in sel_modes]
    )

    # Add value labels
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', label_type='center', fontsize=8)

    # Format plot
    plt.title(f"Overall Entry Mode Share")
    plt.xlabel("")  # optional: no x-label for a single bar
    plt.ylabel("Share of Modes")
    plt.xticks(ticks=[0], labels=["All Modes"], rotation=0)
    plt.legend(title='Mode', loc='center left', bbox_to_anchor=(1, 0.5))

    # Reverse legend order
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], title='Mode', loc='center left', bbox_to_anchor=(1, 0.5))

    plt.tight_layout()

    if location is not None:
        plt.savefig(f'{location}/mode_summary.png', dpi=300, bbox_inches='tight')

    plt.show()

def create_mode_charts(data, sel_modes, params: list, location: str = None, sim_version: str = 'TCT'):
    # Create folder if not existing
    if location is not None:
        if not os.path.exists(location):
            os.makedirs(location)

    for parameter in params:
        # Copy and bucket
        subset = data.copy()
        subset = subset[subset['mode'].isin(sel_modes)]

        if len(subset[parameter].unique()) > 5:
            subset['bucket'] = qcut_with_smart_labels(subset[parameter], 5)
        else:
            subset['bucket'] = subset[parameter]

            # Compute counts per bucket and mode
        bucket_counts = subset.groupby(['bucket', 'mode'], observed=False)['env_id'].count().unstack()

        # Normalize to get shares
        bucket_shares = bucket_counts.div(bucket_counts.sum(axis=1), axis=0)  # row-wise normalization
        bucket_shares = bucket_shares[sel_modes]

        # Plotting
        plt.figure(figsize=(10, 6))
        ax = bucket_shares.plot(kind='bar', stacked=True, width=0.8, color=[mode_mapping[val] for val in sel_modes])

        # Add value labels
        for container in ax.containers:
            ax.bar_label(container, fmt='%.2f', label_type='center', fontsize=8)

        plt.title(f"Entry Mode Share by {parameter}")
        plt.xlabel(f"{parameter}")
        plt.ylabel("Share of Modes")
        plt.xticks(rotation=0)
        plt.legend(title='Mode', loc='center left', bbox_to_anchor=(1, 0.5))

        # Reverse legend order
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], title='Mode', loc='center left', bbox_to_anchor=(1, 0.5))

        plt.tight_layout()
        if location is not None:
            plt.savefig(f'{location}/{parameter}.png', dpi=300, bbox_inches='tight')

        plt.show()

def create_comp_mode_charts(data, sel_comp_modes, params: list, location: str = None, sim_version: str = 'TCT'):
    # Create folder if not existing
    if location is not None:
        if not os.path.exists(location):
            os.makedirs(location)

    for parameter in params:
        # Copy and bucket
        subset = data.copy()

        if sim_version == 'ROT':
            subset['comp_mode'] = subset['comp_mode'].fillna('Non-FDI')
        else:
            subset['comp_mode'] = subset['comp_mode'].fillna('No Action')

        subset = subset[subset['comp_mode'].isin(sel_comp_modes)]

        if len(subset[parameter].unique()) > 5:
            subset['bucket'] = qcut_with_smart_labels(subset[parameter], 5)
        else:
            subset['bucket'] = subset[parameter]

            # Compute counts per bucket and mode
        bucket_counts = subset.groupby(['bucket', 'comp_mode'], observed=False)['env_id'].count().unstack()

        # Normalize to get shares
        bucket_shares = bucket_counts.div(bucket_counts.sum(axis=1), axis=0)  # row-wise normalization
        bucket_shares = bucket_shares[sel_comp_modes]

        # Plotting
        plt.figure(figsize=(10, 6))
        ax = bucket_shares.plot(kind='bar', stacked=True, width=0.8,
                                color=[comp_mode_mapping[val] for val in sel_comp_modes])

        # Add value labels
        for container in ax.containers:
            ax.bar_label(container, fmt='%.2f', label_type='center', fontsize=8)

        plt.title(f"Competitive Mode Share by {parameter}")
        plt.xlabel(f"{parameter}")
        plt.ylabel("Share of Modes")
        plt.xticks(rotation=0)
        plt.legend(title='Mode', loc='center left', bbox_to_anchor=(1, 0.5))

        # Reverse legend order
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], title='Mode', loc='center left', bbox_to_anchor=(1, 0.5))

        plt.tight_layout()

        if location is not None:
            plt.savefig(f'{location}/{parameter}.png', dpi=300, bbox_inches='tight')
        plt.show()

def create_performance_charts(data, performance_metric, params: list, y_range: list = None, location: str = None, sim_version: str = 'TCT', step=0.1):
    # Copy
    subset = data.copy()
    subset = subset[subset[performance_metric] <= 500]

    # Define chart ranges
    if y_range is None:
        ymin, ymax = find_limits(subset, performance_metric, params, step= step)
        ymin = ymin * 100 - 100
        ymax = ymax * 100 - 100
    else:
        ymin, ymax = y_range[0], y_range[1]


    # Create folder if not existing
    if location is not None:
        if not os.path.exists(location):
            os.makedirs(location)


    if sim_version == 'ROT':
        subset['no_opt_perf_bench'] = subset['no_opt_wealth'] / subset['benchmark_wealth']

    subset[performance_metric] = (subset[performance_metric] - 1) * 100  # Convert to % diff from baseline

    for parameter in params:
        # Define bucket
        if subset[parameter].nunique() > 5:
            num_bins = min(subset[parameter].nunique(), 5)
            subset['bucket'] = qcut_with_smart_labels(subset[parameter], num_bins)
        else:
            subset['bucket'] = subset[parameter]

        # Compute mean performance per bucket
        bucket_means = subset.groupby('bucket', observed=False)[performance_metric].mean().sort_index()

        # Choose colors: red for underperformance, green for over
        colors = ['#d62728' if val < 0 else '#2ca02c' for val in bucket_means]

        # Plotting
        plt.figure(figsize=(8, 6))
        ax = bucket_means.plot(kind='bar', color=colors, width=0.7)

        # Horizontal line at baseline (0%)
        plt.axhline(y=0, color='gray', linestyle='--', linewidth=1)

        plt.ylim(ymin, ymax)
        yticks = np.arange(ymin, ymax + 1, 10)
        ytick_labels = [f"{100 + t:.0f}%" for t in yticks]
        ax.set_yticks(yticks)
        ax.set_yticklabels(ytick_labels)

        # Add value labels
        for i, val in enumerate(bucket_means):
            ax.text(i, val + (ymax - ymin) * (0 + (0.01 if val >= 0 else -0.01)), f"{val:.2f}%", ha='center',
                    va='bottom' if val >= 0 else 'top', fontsize=9)

        plt.title(f"Performance vs Baseline by {parameter}")
        plt.xlabel(parameter)
        plt.ylabel("Performance relative to baseline (%)")
        plt.xticks(rotation=0)
        plt.tight_layout()

        if location is not None:
            plt.savefig(f'{location}/perf_{parameter}.png', dpi=300, bbox_inches='tight')

        plt.show()

def violin_varying_y(data, sel_modes, params: list, show_boxplot = False, location: str = None):
    # Create folder if not existing
    if location is not None:
        if not os.path.exists(location):
            os.makedirs(location)

    # Copy and bucket
    subset = data.copy()

    subset = subset[subset['mode'].isin(sel_modes)]

    hue_var = 'mode'
    palette = {mode: mode_mapping[mode] for mode in sel_modes}

    if show_boxplot:
        inner_val = 'box'
    else:
        inner_val = None

    for param in params:
        # if param == 'time_in_market':
        #    subset = subset[subset['time_in_market']<=3]

        plt.figure(figsize=(8, 6))
        sns.violinplot(data=subset, x=hue_var, hue=hue_var, legend=False, y=param, order=sel_modes, cut=0,
                       palette=palette,
                       inner=inner_val
                       )
        plt.title(f"Distribution of {param} by Mode")
        plt.xticks(rotation=0)

        plt.tight_layout()
        if location is not None:
            plt.savefig(f'{location}/{param}.png', dpi=300, bbox_inches='tight')

        plt.show()

def violin_varying_buckets(data, sel_modes, params: list, y_var, mode_hue = False, show_boxplot = False, location: str = None):
    # Create folder if not existing
    if location is not None:
        if not os.path.exists(location):
            os.makedirs(location)

    subset = data.copy()
    subset = subset[subset['mode'].isin(sel_modes)]

    if mode_hue:
        hue_var = 'mode'
        palette = {mode: mode_mapping[mode] for mode in sel_modes}
        hue_order = sel_modes
    else:
        hue_var = None
        palette = None
        hue_order = None

    if show_boxplot:
        inner_val = 'box'
    else:
        inner_val = None

    for param in params:
        if len(subset[param].unique()) > 5:
            subset['bucket'] = qcut_with_smart_labels(subset[param], 5)
        else:
            subset['bucket'] = subset[param]

        plt.figure(figsize=(8, 6))

        sns.violinplot(data=subset, x='bucket', y=y_var, hue=hue_var, cut=0,
                       hue_order=hue_order,
                       palette=palette,
                       inner=inner_val
                       )
        if mode_hue:
            plt.title(f"Distribution of {y_var.replace("_", " ")} by exercise type and {param}")
        else:
            plt.title(f"Distribution of {y_var.replace("_", " ")} by {param}")

        plt.xticks()
        plt.xlabel(f"{param}")

        if mode_hue:
            plt.legend(loc='upper right')

        plt.tight_layout()
        if location is not None:
            plt.savefig(f'{location}/{param}.png', dpi=300, bbox_inches='tight')
        plt.show()


def plot_shaps(path: str, title: str, top_n: int = 10, output_location: str = None, target_index: int = 0, sim_version = 'TCT'):
    # Load shap value file
    result_raw = torch.load(path, map_location=torch.device('cpu'))

    # Summarize each array
    country_features = result_raw['shap_vals'][0].sum(axis=(3)).mean(axis=1)
    competitor_features = result_raw['shap_vals'][1].sum(axis=(2, 4)).mean(axis=1)
    playhist_features = result_raw['shap_vals'][2].sum(axis=(2, 3, 4)).mean(axis=1, keepdims=True)
    context_feautres = result_raw['shap_vals'][3].mean(axis=1)

    # Concatenate the features and map to naming (use absolute values to highlight magnitude)
    all_shap = np.concatenate([country_features, context_feautres, competitor_features, playhist_features], axis=1)

    all_shap_sel = all_shap[target_index, :]

    shap_ranking_result = pd.DataFrame(all_shap_sel, index=feature_names[sim_version], columns=['feature_importances'])
    shap_ranking_result = shap_ranking_result.sort_values(by='feature_importances', ascending=False)

    # Create chart for top 10 features
    top_n = top_n  # Change this to show more or fewer features

    # Sort and filter to top N features
    shap_ranking_result['abs_features'] = shap_ranking_result['feature_importances'].abs()
    df_top = shap_ranking_result.sort_values(by='abs_features', ascending=False).head(top_n)
    df_top = df_top.sort_values(by='feature_importances', ascending=True)  # for better barh order

    # Plot
    plt.figure(figsize=(8, 0.4 * top_n + 2))  # Dynamically adjust height
    bars = plt.barh(df_top.index, df_top['feature_importances'], color='steelblue')

    plt.xlabel("Feature Importance (SHAP Magnitude)")
    plt.title(f"{title} - Top {top_n} Feature Importances")

    plt.axvline(0, color='black', linewidth=1)

    # Optional: annotate bars with exact values
    plt.bar_label(bars, fmt='%.2f', fontsize=8)

    plt.tight_layout()

    if output_location is not None:
        if not os.path.exists(output_location):
            os.makedirs(output_location)
        plt.savefig(f'{output_location}/{title}.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_shap_deltas(path: str, title: str, top_n: int = 10, output_location: str = None, sim_version = 'TCT'):
    # Load shap value file
    result_raw = torch.load(path, map_location=torch.device('cpu'))

    # Summarize each array
    country_features = result_raw['shap_vals'][0].sum(axis=(3)).mean(axis=1)
    competitor_features = result_raw['shap_vals'][1].sum(axis=(2, 4)).mean(axis=1)
    playhist_features = result_raw['shap_vals'][2].sum(axis=(2, 3, 4)).mean(axis=1, keepdims=True)
    context_feautres = result_raw['shap_vals'][3].mean(axis=1)

    # Concatenate the features and map to naming (use absolute values to highlight magnitude)
    all_shap = np.concatenate([country_features, context_feautres, competitor_features, playhist_features], axis=1)

    all_shap_sel = all_shap[0, :] - all_shap[1, :]

    shap_ranking_result = pd.DataFrame(all_shap_sel, index=feature_names[sim_version], columns=['feature_importances'])
    shap_ranking_result = shap_ranking_result.sort_values(by='feature_importances', ascending=False)

    # Create chart for top 10 features
    top_n = top_n  # Change this to show more or fewer features

    # Sort and filter to top N features
    shap_ranking_result['abs_features'] = shap_ranking_result['feature_importances'].abs()
    df_top = shap_ranking_result.sort_values(by='abs_features', ascending=False).head(top_n)
    df_top = df_top.sort_values(by='feature_importances', ascending=True)  # for better barh order

    # Plot
    plt.figure(figsize=(8, 0.4 * top_n + 2))  # Dynamically adjust height
    bars = plt.barh(df_top.index, df_top['feature_importances'], color='steelblue')

    plt.xlabel("Feature Importance (SHAP Magnitude)")
    plt.title(f"{title} - Top {top_n} differences in Feature Importances")

    plt.axvline(0, color='black', linewidth=1)

    # Optional: annotate bars with exact values
    plt.bar_label(bars, fmt='%.2f', fontsize=8)

    plt.tight_layout()

    if output_location is not None:
        if not os.path.exists(output_location):
            os.makedirs(output_location)
        plt.savefig(f'{output_location}/{title}.png', dpi=300, bbox_inches='tight')
    plt.show()