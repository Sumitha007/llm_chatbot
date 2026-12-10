import dotenv
import os
from openai import OpenAI
import tiktoken
from transformers import AutoTokenizer
import time

dotenv.load_dotenv()

llm = OpenAI(
    api_key=os.getenv('GROQ_API_KEY'),
    base_url='https://api.groq.com/openai/v1'
)

class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )
        self.messages = [
            {
                'role': 'system',
                'content': '''You are a helpful assistant. Your name is Neon_bot.
                Introduce yourself  in the first message and answer the questions in a friendly manner.
                Give short and helpful answers. If you don't know the answer.'''
            }
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        self.iteration = 0
    def trim_messages(self, max_number = 4):
        if len(self.messages)<max_number:
            return
        system_messages = [m for m in self.messages if m['role']=='system']
        other_messages = [m for m in self.messages if m['role']!='system']
        trimmed_messages =other_messages[-max_number:]
        self.messages = [*system_messages, *trimmed_messages]

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return
        system_messages = [m for m in self.messages if m['role']=='system']
        other_messages = [m for m in self.messages if m['role']!='system']

        early_messages, last_messages = (other_messages[0:5], other_messages[5:])

        response = self.llm.chat.completions.create(
            model = 'openai/gpt-oss-20b',
            messages = [
                {
                    'role': 'system',
                    'content': 'Summarize the following conversation in a few sentences, keeping key facts and decisions'
                }, *early_messages
            ]
        )

        summarized_message = {
            'role': 'system',
            'content': f'''This is a summary of the five early messages:
            {response.choices[0].message.content}'''
        }

        self.messages = [*system_messages, summarized_message, *last_messages]
        print("Sumarization was successful")

    def bot(self, message):
        self.messages.append({
            'role': 'user',
            'content': message
        })
        response = self.llm.chat.completions.create(
            model = 'openai/gpt-oss-20b',
            messages = self.messages,
            stream = True
        )
        response_text = ''
        for chunk in response:
            if chunk.choices:   
                delta =chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    time.sleep(0.05)

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens
        print()

        self.messages.append({
            'role': 'assistant',
            'content': response_text
        })
        self.summarize_messages()
        return response_text

    def chat(self):
        encoding = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
        while True:
            self.iteration += 1
            user_input = input('Ask Something: (type "q" to terminate):').strip().lower()
            if user_input == 'q':
                print('Good Luck')
                break
            token_count =len(encoding.encode(user_input))
            if(token_count>10):
                print("Token count exceeded. Please enter a shorter message.")
                continue
            if(self.total_tokens>3000):
                print("Unfortunately, the total token limit has been exceeded. Please start a new session.")
                break
            self.bot(user_input)

    def report(self):
        for message in self.messages:
            print(message)
        print(f'Total tokens used: {self.total_tokens}')
        print(f'${(self.input_tokens*0.05 + self.output_tokens*0.08)/1_000_000}')

def main():
    bot = ChatBot()
    bot.chat()
    bot.report()

if __name__ == '__main__':
    main()
