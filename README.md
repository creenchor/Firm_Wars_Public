# MA_Firm_Wars
Repository for dissertation with title "Artificial Intelligence in International Strategy: Designing and Evaluating Computational Decision-Makers".

The repository covers scripts to reproduce results for all 3 papers, as well as enabling scripts for tuning and hyperparameter exploration. 


## Environment Preparation

To set up the python environment and install all required dependencies, use `poetry install`.

I used a SLURM cluster to run model training and evaluations. I recommend the same for any reproduction efforts. Model training takes 4-8 days for the TCT and ROT papers respectively. MCTS pre-training can take significantly longer without distribution across multiple nodes. 

## Repository Structure
- `Analysis/` - Scripts for calibration, evaluation, and SHAP analysis
- `Notebooks/` - Jupyter notebooks for calibration checks and results
- `Resources/` - Trained models and experiment data
- `Config/` - YAML configuration files for models and training runs
- `Outputs/` - Designated output folder for raw evaluation data
- `rl_utils/` - Classes & functions required for Reinforcement Learning (RL) pipeline
  - Neural Net Classes
  - Monte Carlo Tree Search (MCTS) training class
  - Proximal Policy Optimization (PPO) training class
  - Utils for feature transformation & evaluation
- `Tuning` - Contains scripts for hyperparameter search and model selection
- `utils/` - General utils
- `strategies/` - Rules-Based, LLM-based and MCTS based agent classes
- `web_gui/` - Streamlit based web-frontend for simulation play
- `web_api/` - Web-based backend for simulation play


## Main Scripts
### firm_world.py
Contains the simulation classes for the TCT and ROT Versions.

### train_model.py
Main entry point for training a new model. Hyperparameters and Model configuration are pulled from the yaml files place in Config folder.


## Paper 1
The full reproduction pipeline looks like this:

### Simulation Calibration:
#### Step 1: 
Create sample based on *random* and *brandaware* agents.
```bash
python Analysis/TCT_world_calibration.py 
  --output_folder_path Outputs/TCT_calibration 
  --calibration_agent random 
  --num_countries 40 60 80 --num_years 30 40 50 --num_agents 2 
  --num_seeds 300 --start_seed 200000
```
```bash
python Analysis/TCT_world_calibration.py 
  --output_folder_path Outputs/TCT_calibration
  --calibration_agent brandaware 
  --num_countries 40 60 80 --num_years 30 40 50 --num_agents 2 
  --num_seeds 150 --start_seed 210000
```

#### Step 2: Evaluate results
1. Run `jupyter notebook` in the console.
2. In the opened browser window navigate to `Notebooks/Calibration_Checks.ipynb`.
3. Walk through all cells of the notebook to produce output charts.

### Results
#### Step 1: Training (Optional)
A pre-trained model file is included in the repo under `Resources/Models`. If you want to train yourself, use below command.  
Hint for num processes and distributed type for MCTS. Hint that path needs to be adjusted if self-trianed model is used
```bash 
python train_model.py --firmworld_version TCT 
--MCTS_pretraining 1 
--num_agents 2 3 5 --num_countries 40 60 80 --num_years 30 40 50 
--num_seeds 5 --start_seed 100000 
--eval_num_seeds 16 --eval_start_seed 150000 
--PPO_Config_path PPO_Config_TCT.yaml 
--output_path Outputs/Models/TCT
``` 

#### Step 2: Generate sample
Produce results by running below code block. Make sure to reference the correct model path.
```bash
python Analysis/evaluate_worlds.py 
  --firmworld_version TCT 
  --output_folder_path Outputs/TCT_evaluation 
  --model_dict_path Resources/Models/TCT_model.pt 
  --num_countries 40 60 80 --num_years 30 40 50 --num_agents 2 3 5 
  --num_seeds 400 --start_seed 300000
  --summarize_only 0
```

#### Step 3: SHAP Analysis
Run SHAP experiments by running 
```bash
python Analysis/shap_tests.py 
  --firmworld_version TCT 
  --model_dict_path Resources/Models/TCT_model.pt 
  --file_path Outputs/TCT_evaluation
```

#### Step 4: Evaluate outputs
1. Run `jupyter notebook` in the console.
2. In the opened browser window navigate to `Notebooks/Data_Analysis_TCT.ipynb`.
3. In the second cell, adjust the path to your TCT folder.
4. Walk through all cells of the notebook to produce output charts.

All Results are stored in your path in a folder `/charts`

## Paper 2
Reproduction pipeline for Paper 2 (details to be added).

### Simulation Calibration:
#### Step 1: 
Create sample to test performance of benchmark agent at various option prices. Used to find balance in simulation parametric range. 
```bash
python Analysis/option_premium_tuning.py 
  --output_folder_path Outputs/ROT_calibration 
  --num_seeds 30 --start_seed 220000
```

#### Step 2: 
Create sample to test best cutoff for heuristic agent to optimize performance. 
```bash
python Analysis/ROT_agent_calibration.py 
  --output_folder_path Outputs/ROT_calibration 
  --num_seeds 30 --start_seed 230000
```

#### Step 3: Evaluate results
1. Run `jupyter notebook` in the console.
2. In the opened browser window navigate to `Notebooks/ROT_calibration.ipynb`.
3. Walk through all cells of the notebook to produce output charts.

### Results
#### Step 1: Training (Optional)
A pre-trained model file is included in the repo under `Resources/Models`. If you want to train yourself, use below command.  
```bash 
python train_model.py --firmworld_version ROT 
--MCTS_pretraining 1
--num_agents 2 3 5 --num_countries 40 60 80 --num_years 30 40 50 
--num_seeds 5 --start_seed 110000
--eval_num_seeds 16 --eval_start_seed 160000
--PPO_Config_path PPO_Config_ROT.yaml 
--output_path Outputs/Models/ROT
``` 


#### Step 2: Generate sample
Produce results by running below code block. Make sure to reference the correct model path.
```bash
python Analysis/evaluate_worlds.py 
  --firmworld_version ROT 
  --output_folder_path Outputs/ROT_evaluation 
  --model_dict_path Resources/Models/ROT_model.pt 
  --num_countries 40 60 80 --num_years 30 40 50 --num_agents 2 3 5 
  --num_seeds 400 --start_seed 350000
  --summarize_only 0
```

#### Step 3: SHAP Analysis
Run SHAP experiments by running 
```bash
python Analysis/shap_tests.py 
  --firmworld_version ROT 
  --model_dict_path Resources/Models/ROT_model.pt
  --file_path Outputs/ROT_evaluation
```

#### Step 4: Evaluate outputs
1. Run `jupyter notebook` in the console.
2. In the opened browser window navigate to `Notebooks/Data_Analysis_ROT.ipynb`.
3. In the second cell, adjust the path to your ROT folder.
4. Walk through all cells of the notebook to produce output charts.


All Results are stored in your path in a folder `/charts`

## Paper 3

For Paper 3, you can either just reproduce the statistical analysis, based on my data provided in resources. Alternatively, I also provide instructions how to set up the experiment for LLMs and humans respectively. 

If you want repeat the experiment in the exact same version, that I use, use this snapshot of the repository. Otherwise, checkout the latest commit. 

### Analyzing experiment data
To reproduce the statistical analysis, based on my sample of LLM runs, expert samples and student samples, use the respective notebook:
1. Run `jupyter notebook` in the console.
2. In the opened browser window navigate to `Notebooks/experiment_analysis.ipynb`.
3. Walk through all cells of the notebook to produce output charts.

### LLM Experiment

#### API Keys
To conduct the experiment for LLMs, you first need to get API Keys from OpenAI, Anthropic, Google and Alibaba.
Please place them under `Strategies/LLM_context/secrets.yaml`. A template can be found in the same folder named `secrets_template.yaml`

#### Running the experiment
To conduct the experiment, run the following command:
```bash
python Analysis/LLM_Experiment.py 
--models gemini-2.5-pro gemini-2.5-flash gpt-5-2025-08-07 gpt-5-mini-2025-08-07 claude-sonnet-4-5-20250929 claude-haiku-4-5-20251001 qwen3-max-2025-09-23 qwen-plus-2025-07-28
```

You can always drop specific models or change to latest versions. The specific simulation specifications are contained within the script.

### Human Experiment
Launch the application as an admin and login using user `admin` and the password `admin`. On the menu navigate to admin and create tokens. Using these any of these tokens you can start the experiment flow (see below.)

From the menu, you can also launch custom play of the simulation. 

```bash
export FIRMWARS_APP_LAYOUT="admin"
poetry run python start_servers.py
```

To start the experimental setup as a human participants, run the following code:
```bash
export FIRMWARS_APP_LAYOUT="experiment"
poetry run python start_servers.py
```

Login using one of the previously created tokens. 

For live use, you need to host both the backend API and the Streamlit front end.