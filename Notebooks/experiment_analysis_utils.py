import pandas as pd
import numpy as np

import statsmodels
import statsmodels.formula.api as smf
import json
import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, ns

import seaborn as sns
import matplotlib.pyplot as plt
import re

def calculate_stats(data):
    print(f'Mean Score: {data['performance'].mean():.2f}')
    print(f'Std of Scores: {data['performance'].std():.2f}')

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)

        model = smf.mixedlm("performance ~ 1", data, groups=data['user_id']).fit \
            (method_kwargs={"warn_convergence": False})

        warnings_counter = 0
        for warning in w:
            if issubclass(warning.category, ConvergenceWarning):
                warnings_counter += 1

        if warnings_counter > 0:
            print('Convergence Warning')
    var_between = model.cov_re.iloc[0 ,0]
    var_within = model.scale

    icc = var_between / (var_between + var_within)
    print(f'ICC: {icc:.2f}')

def extract_info(json_dict):
    results = {}

    try:
        results['attn_1'] = json_dict['attention_check_1'][2]['passed']
        results['attn_2'] = json_dict['attention_check_2'][1]['passed']
        results['attn_3'] = json_dict['attention_check_3']['attention']

        results['compr_1'] = json_dict['attention_check_1'][0]['passed']
        results['compr_2'] = json_dict['attention_check_1'][1]['passed']
        results['compr_3'] = json_dict['attention_check_2'][0]['passed']
        results['compr_4'] = json_dict['attention_check_2'][2]['passed']

        results['nationality'] = json_dict['nationality']
        results['residence'] = json_dict['residence']
        results['age'] = json_dict['age']
        results['gender'] = json_dict['gender']
        results['highest_ed'] = json_dict['highest_ed']

        results['is_IB_scholar'] = 'International Business Scholar' in json_dict['background']
        results['is_Consultant'] = '(Ex) Strategy Consultant' in json_dict['background']
        results['is_Student'] = 'Student' in json_dict['background']

        results['fam_international'] = json_dict['fam_international']
        results['fam_strategy'] = json_dict['fam_strategy']
        results['rat_difficulty'] = json_dict['rat_difficulty']
        results['rat_effort'] = json_dict['rat_effort']
        results['agr_videogames'] = json_dict['agr_videogames']
        results['conf_score'] = json_dict['conf_score']
        results['conf_perf'] = json_dict['conf_perf']
        results['conf_gptpotential'] = json_dict['conf_gptpotential']
    except Exception as e:
        print('Error:' + str(e))
        pass

    return results

def winsorize_by_group(df, value_col, group_col, lower=0.05, upper=0.95):
    """
    Winsorize (cap) a numeric column within groups.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    value_col : str
        Name of the numeric column to Winsorize.
    group_col : str
        Column name to group by (e.g., 'task_id' or 'user_id').
    lower : float, optional
        Lower quantile (default = 0.05 for 5th percentile).
    upper : float, optional
        Upper quantile (default = 0.95 for 95th percentile).

    Returns
    -------
    df_out : pd.DataFrame
        Copy of the original DataFrame with an added column
        '<value_col>_winsorized' containing the capped values.
    caps : pd.DataFrame
        DataFrame of per-group lower and upper caps for reference.
    """
    df_out = df.copy()

    # Compute groupwise quantile caps
    caps = (
        df_out.groupby(group_col)[value_col]
        .quantile([lower, upper])
        .unstack()
        .rename(columns={lower: "lower_cap", upper: "upper_cap"})
    )

    # Merge caps back into the dataframe
    df_out = df_out.merge(caps, on=group_col, how="left")

    # Apply winsorization
    df_out[value_col + "_winsorized"] = np.clip(
        df_out[value_col], df_out["lower_cap"], df_out["upper_cap"]
    )

    # Optionally drop helper columns if you only want the result
    df_out = df_out.drop(columns=["lower_cap", "upper_cap"])

    return df_out, caps

def zscore_by_group(df, value_col, group_col=None, suffix="_z"):
    """
    Standardize (z-score) a numeric column globally or within groups.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    value_col : str
        Column to standardize.
    group_col : str or None, optional
        If provided, compute z-scores within each group.
        If None, compute global z-scores.
    suffix : str, optional
        Suffix for the new z-scored column (default = '_z').

    Returns
    -------
    df_out : pd.DataFrame
        Copy of df with a new column '<value_col><suffix>'.
    """
    df_out = df.copy()

    if group_col is None:
        mean = df_out[value_col].mean()
        std = df_out[value_col].std(ddof=0)
        df_out[value_col + suffix] = (df_out[value_col] - mean) / std
    else:
        df_out[value_col + suffix] = (
            df_out.groupby(group_col)[value_col]
            .transform(lambda s: (s - s.mean()) / s.std(ddof=0))
        )

    return df_out

def calc_r2_mixedlm_random_intercept(result):
    """
    Nakagawa & Schielzeth R² for LMMs (random-intercept case).

    r2_marginal   = Var(Xβ) / [Var(Xβ) + Var(u0) + Var(ε)]
    r2_conditional= [Var(Xβ)+Var(u0)] / [Var(Xβ) + Var(u0) + Var(ε)]
    """
    # Fixed-effects linear predictor: X @ beta
    X = result.model.exog
    beta = result.fe_params.values
    yhat_fe = X @ beta
    var_fix = np.var(yhat_fe, ddof=1)

    # Random-intercept variance (assumes random-intercept model)
    var_re = float(result.cov_re.iloc[0, 0])

    # Residual variance
    var_resid = float(result.scale)

    denom = var_fix + var_re + var_resid
    r2_m = var_fix / denom if denom > 0 else np.nan
    r2_c = (var_fix + var_re) / denom if denom > 0 else np.nan
    return r2_m, r2_c

def format_mixedlm_table_clean(
    result,
    model_name="Model 1",
    ci=0.95,
    decimals=3,
    p_val_decimals: int = None,
    fe_only=True,
    add_fit_stats=True,
    line_break="\n",
    var_mapping: dict = None,
    use_pvals=True
):
    """
    Create a single-column regression summary for statsmodels MixedLM results.

    - Cleans categorical names (removes Treatment(...) and [T.xxx]).
    - Formats each row as: 'coef (SE)*** [lo, hi]'
    - Optionally appends N, # Groups, R²_marg, R²_cond (random-intercept case).

    Parameters
    ----------
    result : statsmodels.regression.mixed_linear_model.MixedLMResults
    model_name : str
    ci : float
    decimals : int
    fe_only : bool
        If True: fixed effects only (typical for publication tables).
    add_fit_stats : bool
        If True: append N, # Groups, R²_marg, R²_cond to bottom.

    Returns
    -------
    pandas.DataFrame
    """

    # --- 1) Choose which params to show ---
    if fe_only and hasattr(result, "fe_params"):
        idx = result.fe_params.index
        coefs = result.fe_params.copy()
        ses = (
            pd.Series(result.bse_fe, index=idx)
            if hasattr(result, "bse_fe")
            else result.bse.loc[idx]
        )
        pvals = result.pvalues.loc[idx]
        ci_df = result.conf_int(alpha=1 - ci).loc[idx]
    else:
        idx = result.params.index
        coefs, ses, pvals = result.params.copy(), result.bse.copy(), result.pvalues.copy()
        ci_df = result.conf_int(alpha=1 - ci)

    # --- 2) Clean variable names without making ':' ambiguous ---
    raw_names = idx.to_series().astype(str)

    # 2a) Clean categorical variable levels ONLY, using '=' instead of ':'
    #     C(var, Treatment(reference=...))[T.level]  -->  var=level
    cat_pattern = re.compile(
        r"C\(([^,]+),\s*Treatment\(reference=.*?\)\)\[T\.([^]]+)\]"
    )

    def clean_categorical_tokens(s: str) -> str:
        def repl(m):
            var = m.group(1)
            level = m.group(2)
            # If level labels themselves contain ':', replace it with a safe character
            # so it will NOT be mistaken for an interaction separator later.
            level = level.replace(":", " ")
            return f"{var}={level}"

        return cat_pattern.sub(repl, s)

    clean_names = raw_names.apply(clean_categorical_tokens)

    # 2b) Convert true interactions ( ':' from Patsy ) into '×'
    #     At this point, ':' ONLY means interaction, because we never used it for dummies.
    def convert_interactions(name: str) -> str:
        if ":" not in name:
            return name
        # Patsy uses ':' for any order of interactions: X:Y, A:B:C, etc.
        parts = name.split(":")
        return " × ".join(parts)

    clean_names = clean_names.apply(convert_interactions)

    # --- 2c) Convert var=level into JIBS-style 'Var: Level' labels ---
    def jibs_label(name):
        # only convert simple var=level patterns (not interactions)
        if "=" in name and "×" not in name:
            var, level = name.split("=", 1)
            return f"{var}: {level}"

        # interactions like 'var=level × other=level' need both sides cleaned
        if "×" in name:
            parts = [p.strip() for p in name.split("×")]
            cleaned = []
            for p in parts:
                if "=" in p:
                    v, l = p.split("=", 1)
                    cleaned.append(f"{v}: {l}")
                else:
                    cleaned.append(p)
            return " × ".join(cleaned)

        return name

    clean_names = clean_names.apply(jibs_label)

    # --- 2d) Replace variable names with prettier names
    def pretty_name(name: str, var_mapping: dict) -> str:
        """
        name: a cleaned label like
              'version: ROT'
              'group_1: Claude Haiku × version: ROT'
              'num_countries'
        var_mapping: dict like {'version': 'Simulation Version', 'num_countries': 'Number of countries'}
        """

        # Split interaction terms
        parts = [p.strip() for p in name.split("×")]
        new_parts = []

        for p in parts:
            # Case 1: category label 'var: level'
            if ":" in p:
                var, level = p.split(":", 1)  # only split at first ':'
                var = var.strip()
                level = level.strip()
                var_clean = var_mapping.get(var, var)
                new_parts.append(f"{var_clean}: {level}")
            else:
                # Case 2: plain variable name
                new_parts.append(var_mapping.get(p, p))

        return " × ".join(new_parts)

    clean_names = clean_names.apply(lambda s: pretty_name(s, var_mapping))

    # --- 3) Stars helper ---
    def stars(p):
        return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""

    def pval_text(p, decimals=3):
        threshold = 10 ** (-decimals)
        if p < threshold:
            # Example: decimals=3 → "p < 0.001"
            return f"p < {threshold:.{decimals}f}"

        fmt = f"{{:.{decimals}f}}"
        return f"p = {fmt.format(p)}"

    # --- 4) Format rows ---
    q = f"{{:.{decimals}f}}"
    formatted = []
    for name in idx:
        coef = coefs.loc[name]
        se = ses.loc[name]
        p = pvals.loc[name]
        lo, hi = ci_df.loc[name, 0], ci_df.loc[name, 1]

        p_dec = p_val_decimals if p_val_decimals is not None else decimals

        if use_pvals:
            # JIBS style: coefficient, SE, CI, explicit p-value
            line1 = f"{q.format(coef)} ({q.format(se)})"
            line2 = f"[{q.format(lo)}, {q.format(hi)}]"
            line3 = pval_text(p, p_dec)
            formatted.append(line_break.join([line1, line2, line3]))

        else:
            # Traditional style with asterisks
            line1 = f"{q.format(coef)}{stars(p)}"
            line2 = f"({q.format(se)})"
            line3 = f"[{q.format(lo)}, {q.format(hi)}]"
            formatted.append(line_break.join([line1, line2, line3]))


    table = pd.DataFrame({model_name: formatted}, index=clean_names.values)

    # --- 5) Append fit statistics (N, # groups, R²s) ---
    if add_fit_stats:
        # Observations
        nobs = int(getattr(result, "nobs", np.nan))

        # Number of groups
        try:
            groups_array = result.model.groups  # original grouping vector
            n_groups = int(len(np.unique(groups_array)))
        except Exception:
            # Fallback to label list if available
            labels = getattr(result.model, "group_labels", None)
            n_groups = int(len(labels)) if labels is not None else np.nan

        # R² (random-intercept case)
        r2_m, r2_c = calc_r2_mixedlm_random_intercept(result)

        # Append as rows with empty row labels or named rows
        stats_rows = pd.DataFrame(
            {
                model_name: [
                    str(nobs),
                    str(n_groups),
                    q.format(r2_m) if pd.notnull(r2_m) else "NA",
                    q.format(r2_c) if pd.notnull(r2_c) else "NA",
                ]
            },
            index=["Observations", "Groups", "R² (marg.)", "R² (cond.)"]
        )

        table = pd.concat([table, pd.DataFrame({model_name: [""]}, index=[""]), stats_rows], axis=0)

    return table


def clean_summary(result):
    summ = result.summary()
    tbl = summ.tables[1]
    # Keep variable name, drop "Treatment(...)" and trailing "[T.XXX]"
    tbl.index = (
        tbl.index
        .str.replace(r"C\(([^,]+),\s*Treatment\(reference=.*?\)\)\[T\.", r"\1:", regex=True)
        .str.replace("]", "", regex=False)
    )
    return summ


def load_human_data(user_path, game_path,
                    group_name_0: str = 'human', group_name_1: str = 'human',
                    max_attn_misses: int = 0, max_comp_misses: int = 0):
    """
    Load and preprocess human data (user and game level)
    """

    user_data = pd.read_csv(user_path)

    # Assign grouping
    user_data['group_0'] = group_name_0
    user_data['group_1'] = group_name_1

    # Check for GDPR consent
    user_data = user_data[user_data['GDPR_consent_date'].isnull() == False].reset_index(drop=True)

    # Extract experiment information from JSON field
    extracted_df = user_data['experiment_info'].apply(json.loads).apply(extract_info).apply(pd.Series)
    extracted_df['missing_data'] = extracted_df.isnull().any(axis=1)

    user_data = user_data[
        ['user_id', 'token_id', 'GDPR_consent_date', 'GDPR_consent_version', 'experiment_time_seconds',
         'play_time_seconds'
            , 'group_0', 'group_1'
         ]]
    user_data = pd.concat([user_data, extracted_df], axis=1)

    original_length = len(user_data)

    # Filter for incomplete datasets
    user_data = user_data[user_data['missing_data'] == False]

    incomplete_count = original_length - len(user_data)

    # Calculate share of attention/ comprehension and drop individual columns
    compr_cols = ['compr_1', 'compr_2', 'compr_3', 'compr_4']
    attn_cols = ['attn_1', 'attn_2', 'attn_3']

    user_data['comprehension'] = user_data[compr_cols].mean(axis=1)
    user_data['attention'] = user_data[attn_cols].mean(axis=1)

    user_data.drop(columns=compr_cols, inplace=True)
    user_data.drop(columns=attn_cols, inplace=True)


    # Drop candidates that exceed the allowed fails on attention and comprehension checks
    user_data = user_data[user_data['comprehension'] >= ((len(compr_cols) - max_comp_misses) / len(compr_cols))]
    user_data = user_data[user_data['attention'] >= ((len(attn_cols) - max_attn_misses) / len(compr_cols))]

    # Calculate final statistics and counts
    final_length = len(user_data)
    excluded_count = original_length - final_length - incomplete_count


    print(f'{len(user_data)} users loaded')
    print(f'{incomplete_count} user(s) excluded due to incomplete data')
    print(f'{excluded_count} user(s) excluded based on attention and comprehension checks')


    # Load game data
    game_data = pd.read_csv(game_path)

    # Exclude any unfinished games and the attention check game (num_years == 2)
    game_data = game_data[game_data['game_over'] == 1]
    game_data = game_data[game_data['num_years'] > 2]

    game_data = game_data[
        ['user_id', 'version', 'num_countries', 'seed', 'game_time_seconds', 'performance']]

    # Filter to only complete participants
    game_data = game_data[game_data['user_id'].isin(user_data['user_id'])]

    print(f'{len(game_data)} game observations loaded')

    calculate_stats(game_data)

    return user_data, game_data

def load_LLM_data(model_path, game_path, exclusion_list: list = None):
    """
    Load and preprocess LLM data (model and game level)
    """

    if exclusion_list is None:
        exclusion_list = []

    # Load data
    LLM_game_data = pd.read_csv(game_path)
    LLM_model_data = pd.read_csv(model_path)


    # Drop index columns
    LLM_game_data.drop(columns=['Unnamed: 0'], inplace=True, errors='ignore')
    LLM_model_data.drop(columns=['Unnamed: 0'], inplace=True, errors='ignore')

    # Exclude models from exclusion list
    if len(exclusion_list) > 0:
        LLM_game_data = LLM_game_data[LLM_game_data['model'].isin(exclusion_list) == False]
        LLM_model_data = LLM_model_data[LLM_model_data['model'].isin(exclusion_list) == False]

    LLM_game_data['group_0'] = 'LLM'
    LLM_game_data['group_1'] = LLM_game_data['model']
    LLM_game_data['user_id'] = LLM_game_data['model'] + "_" + LLM_game_data['model_seed'].astype(str)
    LLM_game_data.rename(columns={'total_out_tokens': 'total_out_tokens_game'}, inplace=True)

    LLM_model_data['user_id'] = LLM_model_data['model'] + "_" + LLM_model_data['model_seed'].astype(str)

    LLM_game_data = LLM_game_data[
        ['group_0', 'group_1', 'user_id', 'version', 'num_countries', 'seed', 'game_time_seconds',
         'total_out_tokens_game', 'performance']]

    calculate_stats(LLM_game_data)

    return LLM_model_data, LLM_game_data


def create_sample(user_data, game_data_human, LLM_model_data, LLM_game_data):
    """
    Combine human and LLM data into a full dataset
    """

    # Create copies
    game_data_human_prep = game_data_human.copy()
    user_data_prep = user_data.copy()

    LLM_game_data_prep = LLM_game_data.copy()
    LLM_model_data_prep = LLM_model_data.copy()


    # Create dummies
    user_data_prep['highest_ed'] = user_data_prep['highest_ed'].str.replace(' ', '_')
    cat_dummies = pd.get_dummies(user_data_prep[['gender', 'highest_ed']], prefix='is')
    user_data_prep = pd.concat([user_data_prep, cat_dummies], axis=1)

    # Windsorize and standardize game times and as effort measurement
    game_data_human_prep, caps = winsorize_by_group(game_data_human_prep, 'game_time_seconds', 'seed', lower=0)
    game_data_human_prep = zscore_by_group(game_data_human_prep, value_col="game_time_seconds_winsorized")
    game_data_human_prep['obj_effort_norm'] = game_data_human_prep['game_time_seconds_winsorized_z']

    # Standardize output tokens
    LLM_game_data_prep = zscore_by_group(LLM_game_data_prep, value_col="total_out_tokens_game")
    LLM_game_data_prep['obj_effort_norm'] = LLM_game_data_prep['total_out_tokens_game_z']

    # Columns to be imputed with mean for LLMs
    human_cols_user = ['fam_international', 'fam_strategy', 'rat_difficulty', 'rat_effort',
                       'agr_videogames', 'conf_score', 'conf_perf', 'conf_gptpotential',
                       'age', 'is_Consultant', 'is_IB_scholar'
                       ] + list(cat_dummies.columns)
    for col in human_cols_user:
        LLM_model_data_prep[col] = user_data_prep[col].mean()

    # Impute with target = 1
    LLM_model_data_prep['comprehension'] = 1
    LLM_model_data_prep['attention'] = 1

    # Impute human game level variables with mean
    human_cols_game = ['game_time_seconds_winsorized_z']
    for col in human_cols_game:
        LLM_game_data_prep[col] = game_data_human_prep[col].mean()

    # Impute LLM game level variables with mean
    LLM_cols_game = ['total_out_tokens_game_z']

    for col in LLM_cols_game:
        game_data_human_prep[col] = LLM_game_data_prep[col].mean()

    # Join game and user level data
    full_data_human = pd.merge(game_data_human_prep, user_data_prep, how='left',on='user_id').drop(
        columns=['token_id', 'GDPR_consent_date', 'GDPR_consent_version'])
    full_data_LLM = pd.merge(LLM_game_data_prep, LLM_model_data_prep, how='left', on='user_id').drop(
        columns=['model', 'model_seed', 'timestamp'])

    # Concatenate LLM and humans to full dataset
    full_data = pd.concat([full_data_LLM, full_data_human], axis=0)

    # Define categorical data types
    full_data['group_0'] = full_data['group_0'].astype('category')
    full_data['group_1'] = full_data['group_1'].astype('category')
    full_data['user_id'] = full_data['user_id'].astype('category')
    full_data['version'] = full_data['version'].astype('category')
    full_data['gender'] = full_data['gender'].astype('category')
    full_data['highest_ed'] = full_data['highest_ed'].astype('category')

    # Scale performance
    full_data['performance'] = full_data['performance'] * 100

    # Include game order
    order_mapping = {1008: 1, 1002: 2, 1038: 3, 1044: 4}
    full_data['order'] = full_data['seed'].map(order_mapping)
    full_data['seed'] = full_data['seed'].astype('category')

    # Create human only sample
    full_data_human = full_data[full_data['group_0'] == 'human'].copy()

    # Reset categorical variables
    for col in full_data_human.select_dtypes(["category"]).columns:
        full_data_human[col] = full_data_human[col].cat.remove_unused_categories()

    # Remove LLM only columns
    for col in full_data_human.columns:
        if "token" in col:
            full_data_human.drop(columns=[col], inplace=True)

    return full_data, full_data_human





def df_to_jibs_word_table(
        df: pd.DataFrame,
        filename: str = "table.docx",
        title: str | None = None,
):
    """
    Export a pandas DataFrame to a Word document with:
      - No borders
      - Times New Roman, 10pt
      - First row bold
      - First column bold, left aligned, width 4.5cm
      - Other columns centered, width 3cm
      - Single line spacing
    """

    doc = Document()

    if title:
        p = doc.add_paragraph(title)
        p.style = doc.styles["Title"]

    n_rows, n_cols = df.shape

    # +1 column for row labels
    table = doc.add_table(rows=n_rows + 1, cols=n_cols + 1)
    table.autofit = False

    # --- Remove all borders ---
    tbl = table._element
    for tbl_pr in tbl.xpath(".//w:tblPr"):
        for borders in tbl_pr.xpath(".//w:tblBorders"):
            tbl_pr.remove(borders)

    # Helper: set text + font + alignment + line spacing
    def set_cell(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                 v_align=WD_ALIGN_VERTICAL.CENTER):

        cell.text = str(text)
        cell.vertical_alignment = v_align

        for p in cell.paragraphs:
            p.alignment = align

            # SINGLE LINE SPACING + NO paragraph spacing
            pf = p.paragraph_format
            pf.line_spacing = 1.0
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)

            for run in p.runs:
                run.font.name = "Times New Roman"
                run.font.size = Pt(10)
                run.bold = bold

    def set_row_bottom_border(table, row_idx, border_type="single", size=6, color="000000"):
        """
        Add a bottom border to every cell in a given row.

        border_type: 'single' (solid), 'dashed'
        size: thickness in eighths of a point (6–12 typical)
        """
        row = table.rows[row_idx]

        for cell in row.cells:
            tc = cell._tc
            tcPr = tc.get_or_add_tcPr()

            # Find or create tcBorders
            tcBorders = tcPr.find(ns.qn("w:tcBorders"))
            if tcBorders is None:
                tcBorders = OxmlElement("w:tcBorders")
                tcPr.append(tcBorders)

            # Remove any existing bottom border (avoid stacking/overwriting issues)
            existing_bottom = tcBorders.find(ns.qn("w:bottom"))
            if existing_bottom is not None:
                tcBorders.remove(existing_bottom)

            # Create new bottom border
            bottom = OxmlElement("w:bottom")
            bottom.set(ns.qn("w:val"), border_type)  # 'single' or 'dashed'
            bottom.set(ns.qn("w:sz"), str(size))
            bottom.set(ns.qn("w:space"), "0")
            bottom.set(ns.qn("w:color"), color)

            tcBorders.append(bottom)

    # --- Set column widths ---
    table.columns[0].width = Cm(4.5)  # First column
    # for j in range(1, n_cols + 1):
    #    table.columns[j].width = Cm(3.0)

    # --- Header row ---
    set_cell(table.cell(0, 0), "", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT)

    for j, col in enumerate(df.columns, start=1):
        set_cell(table.cell(0, j), col, bold=True)

    # --- Data rows ---
    for i, idx in enumerate(df.index, start=1):

        # Row label: first column
        set_cell(
            table.cell(i, 0),
            idx,
            bold=True,
            align=WD_ALIGN_PARAGRAPH.LEFT,
        )

        # Data cells
        for j, col in enumerate(df.columns, start=1):
            val = df.iloc[i - 1, j - 1]
            set_cell(
                table.cell(i, j),
                val,
                bold=False,
                align=WD_ALIGN_PARAGRAPH.CENTER,
            )

    # --- Horizontal line formatting (JIBS-style) ---

    total_rows = n_rows + 1  # header + data rows

    # If the table is too short, just do header + last
    if total_rows < 3:
        set_row_bottom_border(table, row_idx=0, border_type="single", size=8)
        set_row_bottom_border(table, row_idx=total_rows - 1, border_type="single", size=8)
    else:
        # SOLID after header row
        set_row_bottom_border(table, row_idx=0, border_type="single", size=8)

        # We interpret:
        # - "After the 6th last row" => row index (total_rows - 6)
        # - "Dashed after all lines after the first row until the 7th last row"
        #   => dashed after rows 1..(total_rows - 7)
        idx_6th_last = total_rows - 6
        idx_7th_last = total_rows - 7

        # Dashed after rows 1..idx_7th_last (only if that range exists)
        if idx_7th_last >= 1:
            for r in range(1, idx_7th_last + 1):
                set_row_bottom_border(table, row_idx=r, border_type="dashed", size=6)

        # Solid after 6th last row (only if it exists as a data row)
        if 1 <= idx_6th_last < total_rows:
            set_row_bottom_border(table, row_idx=idx_6th_last, border_type="single", size=8)

        # SOLID after last row
        set_row_bottom_border(table, row_idx=total_rows - 1, border_type="single", size=8)

    doc.save(filename)
    print(f"Saved Word table to: {filename}")