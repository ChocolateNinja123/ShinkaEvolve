from typing import List, Optional, Dict
from pydantic import BaseModel
import google.generativeai as genai
import time
from .result import QueryResult
from .pricing import GEMINI_MODELS

def query_google(
    client: genai.GenerativeModel,
    model_name: str,
    msg: str,
    system_msg: str,
    msg_history: List = [],
    output_model: Optional[BaseModel] = None,
    model_posteriors: Optional[Dict[str, float]] = None,
    **kwargs,
) -> QueryResult:
    """Query a Google generative model."""
    # Format message history for the Google API
    history = []
    for item in msg_history:
        role = "model" if item["role"] == "assistant" else item["role"]
        history.append({"role": role, "parts": [item["content"]]})

    api_messages = history + [{"role": "user", "parts": [msg]}]

    start_time = time.time()

    if output_model:
        # Instructor-patched client call
        response = client.generate_content(
            api_messages,
            response_model=output_model,
            generation_config=genai.types.GenerationConfig(
                candidate_count=1,
                max_output_tokens=kwargs.get("max_tokens", 4096),
                temperature=kwargs.get("temperature", 0.7),
            )
        )
        response_text = response.model_dump_json(indent=2)
        raw_response = response._raw_response
        prompt_tokens = raw_response.usage_metadata.prompt_token_count
        completion_tokens = raw_response.usage_metadata.candidates_token_count
    else:
        # Regular client call
        response = client.generate_content(
            api_messages,
            generation_config=genai.types.GenerationConfig(
                candidate_count=1,
                max_output_tokens=kwargs.get("max_tokens", 4096),
                temperature=kwargs.get("temperature", 0.7),
            )
        )
        response_text = response.candidates[0].content.parts[0].text
        prompt_tokens = response.usage_metadata.prompt_token_count
        completion_tokens = response.usage_metadata.candidates_token_count

    response_time = time.time() - start_time

    # Calculate cost
    model_pricing = GEMINI_MODELS.get(model_name, {})
    input_price = model_pricing.get("input_price", 0)
    output_price = model_pricing.get("output_price", 0)
    cost = (prompt_tokens * input_price) + (completion_tokens * output_price)
    input_cost = prompt_tokens * input_price
    output_cost = completion_tokens * output_price

    # Update message history
    new_msg_history = msg_history + [
        {"role": "user", "content": msg},
        {"role": "assistant", "content": response_text},
    ]

    # Create and return the QueryResult object
    return QueryResult(
        content=response_text,
        msg=msg,
        system_msg=system_msg,
        new_msg_history=new_msg_history,
        model_name=model_name,
        kwargs=kwargs,
        input_tokens=prompt_tokens,
        output_tokens=completion_tokens,
        cost=cost,
        input_cost=input_cost,
        output_cost=output_cost,
        thought="",
        model_posteriors=model_posteriors,
    )