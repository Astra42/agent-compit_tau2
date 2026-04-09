import json
import os
import re

from dotenv import load_dotenv

from a2a.server.tasks import TaskUpdater
from a2a.types import DataPart, Message, Part, TaskState
from a2a.utils import get_message_text, new_agent_text_message
from openai import AsyncOpenAI

load_dotenv()

SYSTEM_PROMPT = (
    "You are a strict customer service agent. "
    "Follow the policy and tool instructions provided in each message perfectly. "
    "CRITICAL: Your output MUST be ONLY a single valid JSON object containing 'name' and 'arguments' keys. "
    "Do NOT output markdown blocks, conversational text, thinking, reasoning, or anything else outside the JSON object. "
    "IF YOU OUTPUT ANYTHING OTHER THAN VALID JSON, YOU WILL FAIL THE TASK. "
    "Format:\n"
    "{\"name\": \"function_name\", \"arguments\": {\"arg1\": \"val1\"}}"
)

class Agent:
    def __init__(self):
        self.model = os.getenv("TAU2_AGENT_LLM", "nvidia/nemotron-3-super-120b-a12b:free")
        
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set")
            
        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key
        )
        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    async def run(self, message: Message, updater: TaskUpdater) -> None:
        input_text = get_message_text(message)

        await updater.update_status(TaskState.working, new_agent_text_message("Thinking..."))

        self.messages.append({"role": "user", "content": input_text})

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                temperature=0.0,
                max_tokens=1024,
            )
            
            assistant_content = response.choices[0].message.content or ""
            
            # Clean up any potential markdown output by the model despite instructions
            c = assistant_content.strip()
            if c.startswith("```json"):
                c = c[7:]
            if c.startswith("```"):
                c = c[3:]
            if c.endswith("```"):
                c = c[:-3]
            c = c.strip()
            
            try:
                assistant_json = json.loads(c)
                # Keep the clean format for conversation history
                assistant_content = json.dumps(assistant_json)
            except json.JSONDecodeError:
                # Robust JSON extraction
                start_idx = assistant_content.find('{')
                end_idx = assistant_content.rfind('}')
                if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                    try:
                        c = assistant_content[start_idx:end_idx+1]
                        assistant_json = json.loads(c)
                        assistant_content = json.dumps(assistant_json)
                    except json.JSONDecodeError:
                        raise ValueError(f"Could not parse extracted JSON: {c}")
                else:
                    raise ValueError(f"Could not parse JSON from OpenRouter: {assistant_content}")
                    
        except Exception as e:
            print(f"Error during generation or parsing: {e}")
            assistant_json = {
                "name": "respond",
                "arguments": {"content": "I ran into an error processing your request."},
            }
            assistant_content = json.dumps(assistant_json)

        self.messages.append({"role": "assistant", "content": assistant_content})

        await updater.add_artifact(
            parts=[Part(root=DataPart(data=assistant_json))],
            name="Action",
        )
