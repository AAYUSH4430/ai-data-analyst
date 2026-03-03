import anthropic
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
import os
import io
import sys

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

def load_csv(file_path):
    df = pd.read_csv(file_path)
    return df

def get_dataframe_info(df):
    info = f"Columns: {list(df.columns)}\n"
    info += f"Shape: {df.shape}\n"
    info += f"Data types:\n{df.dtypes}\n"
    info += f"First 5 rows:\n{df.head().to_string()}\n"
    info += f"Basic stats:\n{df.describe().to_string()}"
    return info

def ask_analyst(question, df):
    df_info = get_dataframe_info(df)
    
    prompt = f"""You are a data analyst. You have access to a dataset with the following info:

{df_info}

The user asks: {question}

Do two things:
1. Give a clear analytical answer to the question
2. Write Python code using pandas and matplotlib/seaborn to visualize the answer. 
   - Use 'df' as the dataframe variable name
   - Save the chart as 'chart.png' using plt.savefig('chart.png')
   - Always call plt.close() at the end

Format your response exactly like this:
ANALYSIS:
[your analysis here]

CODE:
[python code here]"""

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}]
    )
    
    return message.content[0].text

def run_chart_code(code, df):
    try:
        exec(code, {"df": df, "plt": plt, "sns": sns, "pd": pd})
        print("Chart saved as chart.png!")
    except Exception as e:
        print(f"Chart error: {e}")

def parse_response(response):
    analysis = ""
    code = ""
    
    if "ANALYSIS:" in response and "CODE:" in response:
        parts = response.split("CODE:")
        analysis = parts[0].replace("ANALYSIS:", "").strip()
        code = parts[1].strip()
        if "```python" in code:
            code = code.split("```python")[1].split("```")[0].strip()
        elif "```" in code:
            code = code.split("```")[1].split("```")[0].strip()
    else:
        analysis = response
    
    return analysis, code

# MAIN
print("AI Data Analyst 🤖")
print("==================")
csv_path = input("Enter CSV file path: ")

print("Loading data...")
df = load_csv(csv_path)
print(f"Loaded! Dataset has {df.shape[0]} rows and {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")
print("\nAsk me anything about your data! Type 'quit' to exit.\n")

while True:
    question = input("Your question: ")
    if question.lower() == 'quit':
        break
    
    print("\nAnalysing...")
    response = ask_analyst(question, df)
    analysis, code = parse_response(response)
    
    print(f"\n📊 Analysis:\n{analysis}")
    
    if code:
        print("\nGenerating chart...")
        run_chart_code(code, df)
    
    print("\n" + "="*50 + "\n")