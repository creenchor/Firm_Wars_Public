import ollama
import pydantic
from ollama import Client
import re
from pydantic import BaseModel, Field, ValidationError, model_validator
from typing import Literal, List, Type, Optional
import numpy as np
import pandas as pd
import yaml
import tiktoken
from openai import OpenAI, LengthFinishReasonError
from anthropic import Anthropic
from web_api.api_utils import prepare_playhist
import time
import json

class LLM_agent():

    def __init__(self, device='cpu',
                 model:str = 'llama3:8b',
                 num_context: int = 2048,
                 num_reasoning: int = 12000,
                 internal_thinking: bool = True,
                 temperature: float = 0.0,
                 seed: int = None,
                 retain_memory: bool = False,
                 max_tries: int = 3,
                 api_max_tries: int = 15,
                 memory_max_tokens: int = 300,
                 use_markdown: bool = True,
                 verbose: bool = False,
                 logging_path: str = None
                 ):
        self.agent_type = 'LLM'
        self.device = device

        self.model = model # 'llama3:8b', #deepseek-r1:8b, magistral, mistral, phi4-reasoning, cogito:8b, qwen3:8b, qwen3:14b, gemma3:12b, gemma3:4b, custom_qwen, custom_gemma, custom_deepseek, custom_mistral

        self.use_thinking = internal_thinking
        self.num_reasoning_tokens = num_reasoning
        self.num_context_tokens = num_context
        self.temperature = temperature
        self.seed = seed
        self.retain_memory = retain_memory
        self.memory_max_tokens = memory_max_tokens
        self.max_tries = max_tries
        self.use_markdown = use_markdown

        self.api_max_tries = api_max_tries

        self.verbose = verbose
        self.logging_path = logging_path


        self.write_text(f'Model type: {self.model}')
        self.write_text(f'Thinking: {self.use_thinking}')
        self.write_text(f'Reasoning Tokens: {self.num_reasoning_tokens}')
        self.write_text(f'Context Length: {self.num_context_tokens}')
        self.write_text(f'Temperature: {self.temperature}')
        self.write_text(f'Seed: {self.seed}')
        self.write_text(f'retain_memory: {self.retain_memory}')
        self.write_text(f'memory_max_tokens: {self.memory_max_tokens}')
        self.write_text(f'max_tries: {self.max_tries}')
        self.write_text(f'use_markdown: {self.use_markdown}')


        self.model_map = {'gemini-2.5-pro': {'provider': 'google'},
                          'gemini-2.5-flash': {'provider': 'google'},
                          'gpt-5-2025-08-07': {'provider': 'openai'},
                          'gpt-5-mini-2025-08-07': {'provider': 'openai'},
                          'claude-sonnet-4-5-20250929': {'provider': 'anthropic'},
                          'claude-haiku-4-5-20251001': {'provider': 'anthropic'},
                          'qwen3-max-2025-09-23': {'provider': 'alibaba'},
                          'qwen-plus-2025-07-28': {'provider': 'alibaba'},
                          'deepseek-v3.1:671b-cloud': {'provider': 'ollama_cloud'},
                          }


        self.chat_options = {'num_ctx': self.num_context_tokens,
                             'temperature': self.temperature,
                             'seed': self.seed}


        self.reset_action_counters()

        if self.retain_memory:
            self.memorization_message = (f'Please give a very short summary which action you took and why.'
                                         f'Do not overthink, keep yourself short.'
                                         f'Answer in maximum {self.memory_max_tokens} tokens. ')
            self.memory = {}

        self.context_memory = {}

        self.in_token_counter = {}
        self.out_token_counter = {}

        # Load helper columns
        with open(f'strategies/LLM_context/var_expl.yaml', 'r') as stream:
            self.variables = yaml.safe_load(stream)

        # Load API keys
        with open(f'strategies/LLM_context/secrets.yaml', 'r') as stream:
            self.secrets = yaml.safe_load(stream)['api_keys']

        # Trigger creation of experiment prompts
        self.reset_chat_history()


        if self.use_markdown:
            self.reasoning_message = (
                '\n '
                'This is the list of all countries. '
                'Please note that not all countries are necessarily available for an action. The column **allowed_actions** shows you what you can do for each country. '
                'If you want to expand, choose a country and an action that is available for this country. If no country you like has available actions you can choose to not expand. '
                'This is your chance to reason about you want to do. '
                'Do not overthink. You cannot ask questions. '
                f'Limit yourself to at most {self.num_reasoning_tokens} tokens. '
                'You can just think about which option to choose (including the option to do nothing). '
                'I will then ask you again to deliver your final answer. '
            )
        else:
            self.reasoning_message = (
                '\n '
                'These are the lists of available countries and currently unavailable countries. '
                'You can only expand into countries that are in the list of available countries. '
                'Unavailable countries are for reference only. '
                'The list of available countries may be empty - this means you cannot expand right now. '
                'If countries are available and you want to expand, choose a country and an entry mode/ action that is **allowed** for that country. '
                'If no country you like has available actions you can choose to not expand. '
                'This is your chance to reason about you want to do. '
                f'Limit yourself to at most {self.num_reasoning_tokens} tokens. '
                'Do not overthink. You cannot ask questions. '
                'You can just think about which option to choose (including the option to do nothing). '
                'I will then ask you again to deliver your final answer.'
            )

        # System prompt for final replies
        self.finalization_prompt = ('You are now in the FINALIZATION stage. '
                                    '- Do not include any analysis, reasoning or commentary. '
                                    '- Use only information already derived. '
                                    '- Do not think about the problem. Answer directly. ')

        # Instruction passed directly with country and world context
        self.instruction_message = {}
        self.instruction_message['TCT'] = ('Pick a country and an entry mode. '
                                           'Respond by providing the index of one single country and your preferred entry mode (WOS or JV)'
                                           'If you do not want to expand or no option is allowed, please set both country and mode to None.'
                                           'Do not overthink, keep yourself short and answer in the expected format. '
                                           )


        self.instruction_message['ROT'] = ('Pick a country and an entry mode. '
                                            'Respond by providing the index of one single country and your preferred action: '
                                            'WOS: To enter as WOS or to upgrade (if already present and option was bought)'
                                            'JV: To enter as JV'
                                            'JV_Opt: To enter as JV, but also buy an option'
                                            'Exit: To leave the country (if already present and option was bought).'
                                            'If you do not want to expand or no option is allowed, please set both country and action to None. '
                                           'Do not overthink, keep yourself short and answer in the expected format. '
                                    )


    # Method to get action from game state
    def get_action(self, obs, world_params, competitors, play_hist, action_mask=None, inference=False, game_id: str = None, game_version: str = None, modes=None):

        active_action_possible = True if action_mask.sum() > 1 else False

        inv_lookup = {value: key for key, value in obs['lookup'].items()}

        dict_of_countries = {
            col_idx: {inv_lookup[row_idx]: obs['data'][row_idx, col_idx] for row_idx in range(obs['data'].shape[0])}
            for col_idx in range(obs['data'].shape[1])
        }

        num_countries = len(dict_of_countries)

        if active_action_possible:
            self.create_chat_history(game_version)

            validation_model = make_country_choice_model(num_countries, action_mask, modes)

            # Check if game is already in token counters
            if game_id not in self.in_token_counter.keys():
                self.in_token_counter[game_id] = 0

            if game_id not in self.out_token_counter.keys():
                self.out_token_counter[game_id] = 0

            # Process country data
            country_text = self.prepare_country_data(dict_of_countries, action_mask, modes)

            # Process Playhist data
            comp_text = self.prepare_playhist_data(play_hist, world_params, modes)

            # Process Context data
            context = self.prepare_context_data(world_params, game_id)

            reasoning_message = {'role': 'user',
                               'content':
                                    'Game-ID: ' + str(game_id) +
                                    '\n\nWorld Context: \n' + str(context) +
                                    '\n\nCountry Information: \n' + country_text +
                                    '\n\nPast competitor moves: \n' + comp_text +
                                    '\n\n' + self.reasoning_message
                               }

            self.chat_history.append(reasoning_message)

            # Prompt for initial reasoning
            initial_reasoning, thoughts, in_tokens, out_tokens = self.get_LLM_response(self.chat_history, options = {**self.chat_options, 'num_predict': self.num_reasoning_tokens})

            self.chat_history.append({"role": "assistant", "content": initial_reasoning})
            self.write_text(f'Initial Reasoning Thoughts: {thoughts}')
            self.write_text(f'Initial Reasoning: {initial_reasoning}')

            self.write_text(f'Initial Reasoning In Tokens: {str(in_tokens)}')
            self.write_text(f'Initial Reasoning Out Tokens: {str(out_tokens)}')

            self.in_token_counter[game_id] += in_tokens
            self.out_token_counter[game_id] += out_tokens


            task_primer = {'role': 'system', 'content': self.finalization_prompt}
            task_message =  {'role': 'user', 'content': self.instruction_message[game_version]}

            self.chat_history.append(task_primer)
            self.chat_history.append(task_message)



            successful_action = False
            for i in range(self.max_tries):
                # Final response
                response, thoughts, in_tokens, out_tokens = self.get_LLM_response(self.chat_history,
                                                 schema = validation_model,
                                                 options={**self.chat_options, 'num_predict': 500})


                self.write_text(f'Try {i} Thoughts: {str(thoughts)}')
                self.write_text(f'Try {i} Answer: {str(response)}')
                self.write_text(f'Try {i} In Tokens: {str(in_tokens)}')
                self.write_text(f'Try {i} Out Tokens: {str(out_tokens)}')

                self.in_token_counter[game_id] += in_tokens
                self.out_token_counter[game_id] += out_tokens

                try:
                    checked_response = validation_model.model_validate_json(response)
                    self.chat_history.append({"role": "assistant", "content": str(checked_response)})
                    successful_action = True
                    break
                except Exception as e:
                    self.chat_history.append({"role": "assistant", "content": str(response)})
                    #self.chat_history.append({"role": "assistant", "content": 'Your reply was invalid - Try again!'})
                    self.chat_history.append({"role": "assistant", "content": 'Your move was not allowed. Please look at the column allowed_actions to see what you can do for any country. Try again!'})


            if successful_action == False:
                action = num_countries * len(modes.keys())
                self.invalid_action_counter += 1
                self.chat_history.append({"role": "user", "content": 'Your final try was invalid - You therefore took no action this round!'})
            elif successful_action == True and checked_response.chosen_country == None:
                action = num_countries * len(modes.keys())
                self.chat_history.append({"role": "user", "content": 'You did nothing by choice this round!'})
            else:
                country = checked_response.chosen_country
                mode = modes[checked_response.chosen_mode]

                self.chat_history.append({"role": "user", "content": f'You chose country {country} and mode {checked_response.chosen_mode}'})

                action = country + mode * num_countries

            # If memory is supposed to be retained, give a short prompt to summarize what happend
            if self.retain_memory:
                if successful_action:
                    self.chat_history.append({'role': 'user', 'content': self.memorization_message})

                    response, thoughts, in_tokens, out_tokens = self.get_LLM_response(self.chat_history,
                                                     options={**self.chat_options, 'num_predict': self.memory_max_tokens})

                    self.write_text(f'Action Summary Thoughts: {str(thoughts)}')
                    self.write_text(f'Action Summary In Tokens: {str(in_tokens)}')
                    self.write_text(f'Action Summary Out Tokens: {str(out_tokens)}')

                    self.in_token_counter[game_id] += in_tokens
                    self.out_token_counter[game_id] += out_tokens

                    explanation = response
                else:
                    explanation = 'Your final try was invalid - You therefore took no action this round!'

        else:
            self.write_text('Skipped LLM processing, as no active action is possible')
            action = num_countries * len(modes.keys())
            if self.retain_memory:
                explanation = 'No action was possible - I therefore took no action this round!'

        if self.retain_memory:
            if game_version == 'ROT':
                padding = f'Round {world_params['curr_year']}, Sub-Round: {world_params['curr_sub_round']}'
            else:
                padding = f'Round {world_params['curr_year']}'

            padded = f'{padding}: {explanation}'

            if game_id not in self.memory:
                self.memory[game_id] = []

            self.memory[game_id].append(padded)
            self.write_text(padded)

        self.write_text(f'Final Action: {action}')
        self.action_counter += 1
        return action

    # Method to answer any question
    def answer_question(self, question, answer_template=None):
        self.create_chat_history()

        self.chat_history.append(
            {"role": "user", 'content': question + "\nOnly provide your answer. Do not explain yourself."})

        if answer_template is not None:
            self.chat_history.append({"role": "user",
                                      'content': 'Use this answer template - please return the number of the attribute you want to choose: \n' + str(
                                          answer_template)})

        reply, thoughts, in_tokens, out_tokens = self.get_LLM_response(self.chat_history, schema=None, options={**self.chat_options, 'num_predict': 500})

        return reply

    # Methods for cleaning game state data
    def prepare_country_data(self, dict_of_countries, action_mask, modes):

        num_countries = len(dict_of_countries)

        # Split countries into two separaate dictionaries, depending on whether an action is possible with them or not
        allowed_countries = {}
        other_countries = {}

        action_mask_dict = {}

        for country in dict_of_countries.keys():
            # Prepare interpretable action_mask
            action_mask_dict[country] = {mode: int(action_mask[mode_index * num_countries + country])
                                         for mode, mode_index in modes.items()}

            allowed_counter = 0
            if True == False:
                for mode, flag in action_mask_dict[country].items():
                    dict_of_countries[country][f'{mode}_allowed'] = "Yes" if flag == 1 else "No"
                    allowed_counter += flag
            else:
                allowed_modes = []
                for mode, flag in action_mask_dict[country].items():
                    if flag == 1:
                        allowed_modes.append(mode)
                if len(allowed_modes) == 0:
                    allowed_modes.append("None")

                dict_of_countries[country]['allowed_actions'] = ", ".join(allowed_modes)



            #dict_of_countries[country]['presence'] = "already present" if bool(
            #    (dict_of_countries[country]['presence'])) else 'not present'
            dict_of_countries[country]['country_id'] = country

            if not self.use_markdown:
                if allowed_counter > 0:
                    allowed_countries[country] = dict_of_countries[country]
                else:
                    other_countries[country] = dict_of_countries[country]



        if self.use_markdown:
            all_countries = self.clean_countries_gen(dict_of_countries)
            column_order = [key for key in self.variables['country_vars'].keys() if
                                  key in all_countries[0].keys()]

            dataframe = pd.DataFrame(all_countries, columns=column_order)

            country_text = dataframe.to_markdown(index=False)
        else:
            allowed_countries = self.clean_countries_gen(allowed_countries)
            other_countries = self.clean_countries_gen(other_countries)

            country_text = '\n\n Available Countries: \n' + str(
                allowed_countries) + '\n\n Currently UNAVAILABLE countries - for context only: \n' + str(
                other_countries)

        return country_text

    def prepare_playhist_data(self, play_hist, world_params, modes):
        play_hist_processed = prepare_playhist({'play_hist': play_hist, 'context': world_params}, modes)

        full_playhist_list = []
        for competitor in play_hist_processed.keys():
            for action in play_hist_processed[competitor].values():
                for key, value in action.items():
                    if isinstance(value, (float, np.floating)):
                        action[key] = round(value, 4)

                action['competitor_id'] = competitor
                full_playhist_list.append(action)

        if len(full_playhist_list) == 0:
            comp_text = 'First Round - No Competitor Actions yet'
        else:
            full_playhist_list = self.clean_countries_gen(full_playhist_list)

            if self.use_markdown:
                column_order = [key for key in self.variables['country_vars'].keys() if
                                key in full_playhist_list[0].keys()]

                dataframe = pd.DataFrame(full_playhist_list, columns=column_order)
                comp_text = dataframe.to_markdown(index=False)
            else:
                comp_text = str(full_playhist_list)

        return comp_text

    def prepare_context_data(self, world_params, game_id):
        working_world_params = world_params.copy()

        previous_context = self.context_memory.get(game_id, None)

        if previous_context is not None:
            working_world_params['cumu_profit_delta'] = working_world_params['cumu_profit'] - previous_context['cumu_profit']
            working_world_params['exp_delta'] = working_world_params['exp'] - previous_context['exp']
            working_world_params['brand_value_delta'] = working_world_params['brand_value'] - previous_context['brand_value']

        self.context_memory[game_id] = {'cumu_profit': working_world_params['cumu_profit'],
                                        'exp': working_world_params['exp'],
                                        'brand_value': working_world_params['brand_value']}

        return working_world_params

    def clean_countries_gen(self, country_data):
        working_data = country_data.copy()

        if isinstance(working_data, dict):
            working_data = list(working_data.values())

        result_data = []
        for row in working_data:
            # Replace commitment values with implied mode
            if 'commitment' in row.keys() and row['commitment'] is not None:
                if row['commitment'] == 1:
                    presence_mode = 'WOS'
                elif row['commitment'] == 0.5:
                    presence_mode = 'JV'
                else:
                    presence_mode = None

                row['presence_mode'] = presence_mode
                del row['commitment']


            # Replace competitor presence info
            if 'competitor_presence' in row.keys() and row['competitor_presence'] is not None:
                row['competitor_presence'] = 'Yes' if row['competitor_presence'] > 0 else 'No'

            # Show available local partners as percentage
            if 'curr_avail_partn_count' in row.keys() and row['curr_avail_partn_count'] is not None:
                row['remaining_partner_share'] = f'{row['curr_avail_partn_count'] / row['ori_avail_partn_count'] * 100:.2f}%'
                del row['curr_avail_partn_count']

            # Round floats
            for key, value in row.items():
                if isinstance(value, (float, np.floating)):
                    row[key] = round(value, 4)

            result_data.append({key: value for key, value in row.items() if key in self.variables['country_vars']})

        return result_data

    # Wrapper to router between various LLM provider APIs
    def get_LLM_response(self, chat_history, schema= None, options = None):
        settings = self.model_map.get(self.model, None)
        chat_history = chat_history.copy()

        if settings is None or settings['provider']=='ollama_cloud':
            # Assume Ollama as default
            if schema is not None:
                json_schema = schema.model_json_schema()
            else:
                json_schema = None

            if settings is None:
                client = ollama
            else:
                if settings['provider'] == 'ollama_cloud':
                    client = Client(
                        host="https://ollama.com",
                        headers={'Authorization': 'Bearer ' + self.secrets['ollama_api_key'],}
                    )
                else:
                    print(f'Error: Unknown provider')

            thinking_active=False
            if self.use_thinking:
                if (options.get('num_predict', 100000) >= 3000):
                    thinking_active = True

            try:
                response = client.chat(model=self.model,
                                       messages=chat_history, think=thinking_active,
                                       format=json_schema,
                                       options=options
                                       )

                reply = response.message.content
                thoughts = response.message.thinking
                in_tokens = response.prompt_eval_count
                out_tokens = response.eval_count

            except Exception as e:
                print(f'Error: {e}')
                raise

            return reply, thoughts, in_tokens, out_tokens

        elif settings['provider'] in ['google', 'openai', 'alibaba']:
            if settings['provider'] == 'google':
                client = OpenAI(
                    api_key=self.secrets['google_api_key'],
                    base_url="https://generativelanguage.googleapis.com/v1beta/"
                )
            elif settings['provider'] == 'alibaba':
                client = OpenAI(
                    api_key=self.secrets['alibaba_api_key'],
                    base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
                )
            else:
                client = OpenAI(
                    api_key=self.secrets['openai_api_key'],
                    timeout=1500.0
                )

            arguments = {'model': self.model,
                         'messages':chat_history,
                         }

            if settings['provider'] == 'openai':
                arguments['service_tier'] = "flex"
                arguments['max_completion_tokens'] = options.get('num_predict', None)
            else:
                arguments['max_tokens'] = options.get('num_predict', None)
                arguments['temperature'] = options.get('temperature', None)

            if settings['provider'] == 'alibaba':
                arguments['seed'] = options.get('seed', None)

                if schema is not None:
                    arguments['messages'].append({'role': 'system', 'content': 'Answer in the provided JSON format. Give an answer for "country" and "mode".  Label them exactly like this to ensure you answer can be parsed.'})

            # Induce low reasoning effort, when token budget is small
            if (options.get('num_predict', 100000) < 3000):
                if settings['provider'] == 'google':
                    arguments['reasoning_effort'] = "low"
                elif settings['provider'] == 'alibaba':
                    arguments['extra_body'] = {'enable_thinking': False}
                else:
                    arguments['reasoning_effort'] = "minimal"
            else:
                if settings['provider'] == 'alibaba':
                    arguments['extra_body'] = {'enable_thinking': self.use_thinking}
                    if self.use_thinking:
                        arguments['extra_body']['thinking_budget'] = options.get('num_predict', 100000) // 2


            if schema is not None:
                if settings['provider'] == 'xx':
                    schema_json = schema.model_json_schema()

                    tools = [
                        {'type': 'function',
                         'function': {'name': 'action_output',
                                      'description': 'Return index of the chosen country and the chosen entry mode. '
                                                     'Return Null for no action',
                                      'input_schema': schema_json}}]
                    tool_choice = {'type': 'function', 'function': {'name': 'action_output'}}

                    arguments['tools'] = tools
                    arguments['tool_choice'] = tool_choice
                else:
                    arguments['response_format'] = schema

            for attempt in range(self.api_max_tries):
                try:
                    if schema is None:
                        response = client.chat.completions.create(**arguments)
                    else:
                        #if settings['provider'] == 'alibaba':
                        #    response = client.chat.completions.create(**arguments)
                        #else:
                            response = client.chat.completions.parse(**arguments)

                    reply = response.choices[0].message.content
                    thoughts = ''
                    in_tokens = response.usage.prompt_tokens
                    out_tokens = response.usage.completion_tokens
                    break
                except Exception as e:
                    error_type = getattr(e, "type", "")
                    error_code = getattr(e, "status_code", 0)
                    # Check for internal server error or rate limit errors (429 for OpenAI)
                    if (error_code >= 500 or error_code == 429 or error_type == 'server_error') and ((self.api_max_tries - attempt) > 1):
                        wait = 2**(attempt + 1)
                        print(f'ServerError - retrying in {wait} seconds')
                        time.sleep(wait)
                        continue
                    elif (isinstance(e, ValueError) or isinstance(e, LengthFinishReasonError)) and schema is not None:
                        print(f'LLM provided invalid response. Filling with dummy answer. ')
                        reply = json.dumps({'chosen_country': -1, 'chosen_mode': ""})
                        thoughts = ""
                        in_tokens = 0
                        out_tokens = 0
                        break
                    else:
                        print(f'Error: {e}')
                        raise

            return reply, thoughts, in_tokens, out_tokens

        elif settings['provider'] == 'anthropic':
            client = Anthropic(api_key=self.secrets['anthropic_api_key'],)

            system_prompt, other_prompts = self.consolidate_system_prompts(chat_history)

            arguments = {'model': self.model,
                         'system': system_prompt,
                         'messages': other_prompts
                         }
            arguments['max_tokens'] = options.get('num_predict', None)

            if schema is not None:
                schema_json = schema.model_json_schema()

                tools = [{'name': 'action_output',
                          'description': 'Return index of the chosen country and the entry mode. '
                                         'Return Null for no action',
                          'input_schema': schema_json}]
                tool_choice = {'type': 'tool', 'name': 'action_output'}

                arguments['tools'] = tools
                arguments['tool_choice'] = tool_choice

            thinking_active = False
            if self.use_thinking:
                if (options.get('num_predict', 100000) >= 3000):
                    thinking_active = True
                    thinking_dict = {'type': 'enabled', 'budget_tokens': arguments['max_tokens']//2}
                    arguments['thinking'] = thinking_dict
            else:
                arguments['temperature'] = options.get('temperature', None)

            for attempt in range(self.api_max_tries):
                try:
                    response = client.messages.create(**arguments)

                    if schema is None:
                        reply = "".join(block.text for block in response.content if block.type == 'text')
                    else:
                        tool_calls = [block for block in response.content if block.type == 'tool_use']
                        reply = json.dumps(tool_calls[0].input)

                    if thinking_active:
                        thoughts = "".join(block.thinking for block in response.content if block.type in ['thinking', 'redacted_thinking'])
                    else:
                        thoughts = ""

                    in_tokens = response.usage.input_tokens
                    out_tokens = response.usage.output_tokens
                    break
                except Exception as e:
                    error_type = getattr(e, "type", "")
                    error_code = getattr(e, "status_code", 0)
                    if (error_code >= 500 or error_code == 429 or error_type == 'server_error') and ((self.api_max_tries - attempt) > 1):
                        wait = 2 ** (attempt + 1)
                        print(f'ServerError - retrying in {wait} seconds')
                        time.sleep(wait)
                        continue
                    else:
                        print(f'Error: {e}')
                        raise
            return reply, thoughts, in_tokens, out_tokens

    def consolidate_system_prompts(self, chat_history):
        system_prompts = []
        other_prompts = []

        for prompt in chat_history:
            if prompt['role'] == 'system':
                system_prompts.append(prompt)
            else:
                other_prompts.append(prompt)

        full_system_prompt = "\n".join(prompt['content'] for prompt in system_prompts)

        return full_system_prompt, other_prompts


    # Create chat context
    def load_files_exp(self):
        base_path = 'web_gui/text_inputs'


        with open(f'{base_path}/introduction.md', 'r', encoding='utf-8') as file:
            self.experiment_instructions['introduction'] = file.read()

        with open(f'{base_path}/game_explanation_p1.md', 'r', encoding='utf-8') as file:
            self.experiment_instructions['game_explanation_p1'] = file.read()

        with open(f'{base_path}/game_explanation_p2.md', 'r', encoding='utf-8') as file:
            self.experiment_instructions['game_explanation_p2'] = file.read()

        with open(f'{base_path}/game_help.md', 'r', encoding='utf-8') as file:
            self.experiment_instructions['game_help'] = file.read()

        with open(f'{base_path}/game_help_ROT_supp.md', 'r', encoding='utf-8') as file:
            self.experiment_instructions['game_help_ROT_supp'] = file.read()

        with open(f'strategies/LLM_context/var_expl.yaml', 'r') as stream:
            self.experiment_instructions['var_explanations'] = 'Explanation of variables' + str(self.variables)

    def create_chat_history(self, game_version: str = None):
        self.chat_history = []

        for key, item in self.experiment_instructions.items():
            if key == 'game_help_ROT_supp':
                if game_version == 'ROT':
                    self.chat_history.append({"role": "system", 'content': item})
            else:
                self.chat_history.append({"role": "system", 'content': item})

        if self.retain_memory:
            if self.memory:
                self.chat_history.append({"role": "assistant",
                                          'content': 'This is the summary of my previous decisions and if available the performance I achieved in that game: \n'
                                                     + str(self.memory)})

    def reset_chat_history(self):
        self.experiment_instructions = {}

        self.experiment_instructions[
            'init_prompt'] = 'You are an international managament expert participating in an experiment. Your goal is to score as best as possible.'
        self.load_files_exp()
        self.chat_history = []

    # Parse country and mode choice from json reply
    def parse_choice(self, response):
        """
        Extract index and entry mode from a string like '12-JV' or '14-WOS'.
        Returns (index: int, mode: str) or (None, None) if parsing fails.
        """
        match = re.match(r"^\s*(\d{1,2})\s*-\s*(WOS|JV)\s*$", response.strip(), re.IGNORECASE)
        if match:
            index = int(match.group(1))
            mode = match.group(2).upper()
            return index, mode
        else:
            return None, None


    # Print and log to file
    def write_text(self, text: str):
        if self.verbose:
            print(text)

        if self.logging_path is not None:
            with open(f'{self.logging_path}/log.txt', "a", encoding="utf-8") as f:
                f.write("\n" + text)

    # Reset action counters
    def reset_action_counters(self):
        self.invalid_action_counter = 0
        self.action_counter = 0


def make_country_choice_model(num_countries: int, action_mask:  np.ndarray, modes) -> Type[BaseModel]:

    mode_literal = Literal[tuple(modes.keys())]

    class CountryChoice(BaseModel):
        model_config = pydantic.ConfigDict(extra='forbid')

        chosen_country: Optional[int] = Field(default=None, ge=0, le=num_countries-1, alias='country')
        chosen_mode: Optional[mode_literal] = Field(default=None, alias='mode')


        @model_validator(mode='after')
        def validate_action_id(self) -> 'CountryChoice':
            # Case: Do Nothing
            if self.chosen_country is None and self.chosen_mode is None:
                return self

            # If one is None but not both: invalid
            if self.chosen_country is None or self.chosen_mode is None:
                raise ValueError("Both chosen_dict and chosen_mode must be set, or both must be None for 'Do Nothing'.")

            # Standard case: compute action_id and check mask
            mode_index = modes[self.chosen_mode]
            action_id = self.chosen_country + mode_index * num_countries

            if action_id >= len(action_mask):
                raise ValueError(f"Action ID {action_id} is out of range.")
            if action_mask[action_id] != 1:
                raise ValueError(f"Action ID {action_id} is not allowed (masked out).")

            return self

    return CountryChoice

def num_tokens_from_messages(messages: list[dict], model: str = "gpt-3.5-turbo") -> int:
    """
    messages: list of { "role": "...", "content": "...", optionally "name": "..." }
    This mirrors how OpenAI counts tokens in ChatCompletion (with a few fixed overheads).
    """
    encoding = tiktoken.encoding_for_model(model)
    num_tokens = 0

    # According to OpenAI’s rules (for “gpt-3.5-turbo” / chat models),
    # there is a fixed cost per message and some extra tokens.
    # The rules may change, so libraries often wrap this logic.
    for msg in messages:
        # e.g. each message “starts” with 4 tokens (for role, etc), per older documentation
        # But better: use the “num_tokens_from_messages” approach that accounts for name etc.
        num_tokens += 4  # base cost per message

        for key, value in msg.items():
            if key == "content" or key == "role" or key == "name":
                num_tokens += len(encoding.encode(value))
        if "name" in msg:
            # there’s an adjustment when name is present
            num_tokens -= 1
    # plus 2 tokens for priming the assistant reply
    num_tokens += 2
    return num_tokens