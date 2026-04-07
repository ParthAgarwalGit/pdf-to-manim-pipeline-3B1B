import os
from dotenv import load_dotenv
load_dotenv('keys.env', override=True)

import openai
client = openai.OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
r = client.chat.completions.create(model='gpt-4o-mini', messages=[{'role':'user','content':'Say hi'}], max_tokens=5)
print(f'OpenAI: {r.choices[0].message.content}')

import anthropic
client = anthropic.Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
r = client.messages.create(model='claude-sonnet-4-20250514', max_tokens=5, messages=[{'role':'user','content':'Say hi'}])
print(f'Anthropic: {r.content[0].text}')
