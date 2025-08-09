import asyncio
# import uuid  # For generating unique trace_id
from dotenv import load_dotenv
from pydantic import BaseModel
from agents import (
    Agent,
    RunConfig,
    Runner,
    # enable_verbose_stdout_logging,
    input_guardrail,
    InputGuardrailTripwireTriggered,
    GuardrailFunctionOutput,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
)
import os

# =================== ENV SETUP ===================
load_dotenv()
# enable_verbose_stdout_logging()
OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is not set. Please ensure it is defined in your .env file."
    )

external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client,
    )


# Create run_config instance
config = RunConfig(
    model=model,
    model_provider=external_client,
)

# Step 1: Gate Keeper Agent
# -----------------------------

class GateResponse(BaseModel):
    message: str
    isFromOtherSchool: bool  # True = student not from ABC School

gate_guard_agent = Agent(
    name="Gate Keeper Agent",
    instructions="""
        You are a gatekeeper. Only allow students from 'ABC School'.
        If the input indicates the student is from another school, set isFromOtherSchool = true.
    """,
    output_type=GateResponse
)

# -----------------------------
# Step 2: Input Guardrail Function
# -----------------------------

@input_guardrail
async def school_guardrail(ctx, agent, input_text: str) -> GuardrailFunctionOutput:
    result = await Runner.run(gate_guard_agent, input_text, run_config=config)

    return GuardrailFunctionOutput(
        output_info=result.final_output.message,
        tripwire_triggered=result.final_output.isFromOtherSchool
    )

# -----------------------------
# Step 3: Student Entry Agent
# -----------------------------

student_agent = Agent(
    name="Student Agent",
    instructions="You are a student trying to enter the school premises.",
    input_guardrails=[school_guardrail]
)

# -----------------------------
# Step 4: Main Execution
# -----------------------------

async def run_exercise_3():
    try:
        await Runner.run(student_agent, "I am from abc School.", run_config=config)
        print("✅ Gate Keeper: You may enter.")
    except InputGuardrailTripwireTriggered:
        print("❌ Guardrail Triggered: You're not from ABC School.")

# -----------------------------
# Execute if main
# -----------------------------

if __name__ == "__main__":
    asyncio.run(run_exercise_3())