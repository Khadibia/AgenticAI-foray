from smolagents import CodeAgent, DuckDuckGoSearchTool, FinalAnswerTool, InferenceClientModel, load_tool, tool
import datetime
import requests
import pytz
import yaml
from final_answer import FinalAnswerTool
from Gradio_UI import GradioUI

@tool
def my_custom_tool(input: str) -> str:
    """My tool. It does nothing yet
    Args:
        input (str): the input to my tool
    """
    return f"Hello, you called my custom tool with input: {input}"

@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """A tool that gets the current local time in a specified timezone.
    Args:
        timezone (str): The timezone for which to get the current time.
    Returns:
        str: The current time in the specified timezone.
    """
    try:
        tz = pytz.timezone(timezone)
        # Get current time in that timezone
        local_time = datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        return f'The current time in {timezone} is {local_time}.'
    except Exception as e:
        return f"Error fetching timezone {timezone}: {e}"
    

# The Agent
final_answer = FinalAnswerTool()
model = InferenceClientModel(
    max_tokens=2096,
    temperature=0.5,
    model_id='Qwen/Qwen2.5-Coder-32B-Instruct',
    )


# Import tool from Hub
image_generation_tool = load_tool("agents-course/text-to-image", trust_remote_code=True)

with open('prompts.yaml', 'r') as stream:
    prompt_templates = yaml.safe_load(stream)

# Code Agent
agent = CodeAgent(
    tools=[get_current_time_in_timezone, my_custom_tool, final_answer],
    model=model,
    #prompt_templates=prompt_templates,
    planning_interval=None,
)


GradioUI(agent).launch()