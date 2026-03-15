from pathlib import Path

# Player for which human user submits actions
default_player = 'firm_0'

base_params = {
    'session_id': None,
    'version': 'TCT',
    'num_countries': 40,
    'num_years': 15,
    'num_agent': 3,
    'seed': 3,
    'opponent_type': 'RB',
    'advisor': None,
    'data_dict': {}
}

# Define default storage paths
default_path = Path('test/webroot_dumps')

sub_paths = {
    'world': default_path / 'worlds',
    'obs': default_path / 'observations',
    'results': default_path / 'results',
    'db': default_path / "webroot.db"
}

AI_model_paths = {
    'TCT': Path('Resources/Models/TCT_model.pt'),
    'ROT': Path('Resources/Models/ROT_model.pt')
}