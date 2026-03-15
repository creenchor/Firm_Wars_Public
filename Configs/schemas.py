# Columns used in generating game summaries
BASE_COLS = [
    # identifiers
    "env_id",
    "world_version",
    "agent_id",

    # game params
    "num_countries",
    "num_years",
    "num_sub_rounds",
    "num_firms",
    "num_modes",

    # env parameters
    "LoF_strength",
    "LoF_decay",
    "JV_local_mitigation",
    "comp_int",
    "fma",
    "base_min_cap",
    "saving_rate",
    "peak_y_in_ib",
    "foreign_asset_weight",
    "local_global_exch_fact",
    "exp_comp_power",
    "brand_power",
    "brand_degradation",
    "exp_int_uncert_power",
    "loc_partn_int_uncert_power",
    "int_uncert_power",
    "initial_capital",
    "partner_scaling_factor",

    # state params
    "exp_level",
    "brand_value",
    "cumu_profits",
    "wealth",
    "wealth_share",
    "year",
    "sub_round",

    # action / mode
    "raw_action",
    "mode_id",
    "mode",

    # only when raw_mode != "No Action" (otherwise should be NaN)
    "country",
    "govern_infra",
    "distance",
    "market_potential",
    "chosen_partners_integrity",
    "comp_mode",

    # only when raw_mode != "Exit" and raw_mode != "No Action" (otherwise should be NaN)
    "first_profit",
    "mean_profits",
    "cost",
    "first_profit_ratio",
    "mean_profit_ratio",

    # horizons
    "mean_profit_5y",
    "mean_profit_5y_ratio",
    "blended_investment_5y",
    "blended_investment_5y_ratio",
    "learning_improvement_5y",

    "mean_profit_10y",
    "mean_profit_10y_ratio",
    "blended_investment_10y",
    "blended_investment_10y_ratio",
    "learning_improvement_10y",

    "mean_profit_15y",
    "mean_profit_15y_ratio",
    "blended_investment_15y",
    "blended_investment_15y_ratio",
    "learning_improvement_15y",
]

# Additional columns for ROT games
ROT_COLS = [
    "option_premium_base",
    "option_duration",
    "time_to_expiry",
    "option_premium",
    "time_in_market",
    "market_potential_entry",
    "comp_presence",
]
