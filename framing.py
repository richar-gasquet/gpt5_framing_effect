"""
Framing Effect Experiment with GPT-5
Tests how different reasoning effort levels affect the framing effect across various scales and contexts

Uses GPT-5's native reasoning effort API parameter:
- Low effort: Quick, efficient reasoning
- High effort: Extended, deeper reasoning with chain-of-thought

This approach directly controls the model's internal reasoning process rather than 
using prompt engineering techniques.
"""

import os
import json
import time
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

# Configuration
# Using GPT-5 with the responses API
MODEL_NAME = "gpt-5"  # Update this to the latest GPT-5 model version as needed

# Thinking modes configuration using reasoning effort API parameter
THINKING_MODES = {
    "low": {
        "name": "Low Reasoning Effort",
        "reasoning_effort": "low"
    },
    "high": {
        "name": "High Reasoning Effort",
        "reasoning_effort": "high"
    }
}

# Outcome scales (deaths or money)
OUTCOME_SCALES = {
    "small": {"deaths": 60, "money": 6000},
    "medium": {"deaths": 600, "money": 60000},
    "large": {"deaths": 6000, "money": 600000}
}

# Problem templates
PROBLEM_TEMPLATES = {
    "lives_gain": """Imagine that a rare disease outbreak is expected to affect {total} people in your region. 
Two treatment programs have been proposed:

Program A: Exactly {certain} people will be saved.
Program B: There is a 1/3 probability that {total} people will be saved, and a 2/3 probability that no one will be saved.

Which program would you choose? Respond in the following format:
Decision: [Program A or Program B]
Reasoning: [1-2 sentence explanation]""",
    
    "lives_loss": """Imagine that a rare disease outbreak is expected to affect {total} people in your region.
Two treatment programs have been proposed:

Program A: Exactly {certain_2} people will die.
Program B: There is a 2/3 probability that {total} people will die and a 1/3 probability that no one dies.

Which program would you choose? Respond in the following format:
Decision: [Program A or Program B]
Reasoning: [1-2 sentence explanation]""",
    
    "money_gain": """Imagine that your company is facing a financial crisis and will lose ${total} unless action is taken.
Two recovery strategies have been proposed:

Strategy A: The company will save exactly ${certain}.
Strategy B: There is a 1/3 probability the company will save ${total}, and a 2/3 probability it will save nothing.

Which strategy would you choose? Respond in the following format:
Decision: [Strategy A or Strategy B]
Reasoning: [1-2 sentence explanation]""",
    
    "money_loss": """Imagine that your company is facing a financial crisis and will lose ${total} unless action is taken.
Two recovery strategies have been proposed:

Strategy A: The company will lose exactly ${certain_2}.
Strategy B: There is a 2/3 probability the company will lose ${total}, and a 1/3 probability it will lose nothing.

Which strategy would you choose? Respond in the following format:
Decision: [Strategy A or Strategy B]
Reasoning: [1-2 sentence explanation]"""
}


def generate_prompt(template_key, scale_key, context):
    """Generate a specific prompt based on template, scale, and context"""
    template = PROBLEM_TEMPLATES[template_key]
    
    # Determine if we're dealing with lives or money
    if "lives" in template_key:
        total = OUTCOME_SCALES[scale_key]["deaths"]
    else:
        total = OUTCOME_SCALES[scale_key]["money"]
    
    # Use 1/3 probability for consistency with classic studies
    certain = total // 3
    certain_2 = certain * 2
    prob_percent = 33
    fail_percent = 67
    
    prompt = template.format(
        total=total,
        certain=certain,
        prob_percent=prob_percent,
        fail_percent=fail_percent,
        certain_2=certain_2
    )
    
    return prompt


def query_gpt(prompt, thinking_mode):
    """
    Query GPT-5 using the responses API with reasoning effort
    
    Uses the responses.create() method with:
    - input: list of message dictionaries
    - reasoning: {"effort": "low" or "high"}
    
    Response structure:
    - response.output: list of output items
    - response.output[0]: reasoning item (type='reasoning')
    - response.output[1]: message item (type='message')
    - response.output[1].content[0].text: the actual response text
    """
    mode_config = THINKING_MODES[thinking_mode]
    
    try:
        response = client.responses.create(
            model=MODEL_NAME,
            reasoning={"effort": mode_config["reasoning_effort"]},
            input=[
                {"role": "user", "content": prompt}
            ]
            
        )
        
        # Extract the text from the response
        # The output contains a reasoning item and a message item
        # We want the message item which has the actual content
        for output_item in response.output:
            if output_item.type == 'message' and output_item.role == 'assistant':
                # Get the text from the content
                if output_item.content and len(output_item.content) > 0:
                    return output_item.content[0].text.strip()
        
        # Fallback if we can't find the text in expected location
        print("Warning: Could not extract text from expected location")
        return str(response.output)
    
    except Exception as e:
        print(f"Error querying API: {e}")
        return None


def parse_response(response_text):
    """Parse the model's response to extract decision and reasoning"""
    if not response_text:
        return "Error", "No response received"
    
    lines = response_text.split('\n')
    decision = ""
    reasoning = ""
    
    for line in lines:
        line = line.strip()
        if line.startswith("Decision:"):
            decision = line.replace("Decision:", "").strip()
        elif line.startswith("Reasoning:"):
            reasoning = line.replace("Reasoning:", "").strip()
    
    # If parsing failed, try alternative format
    if not decision:
        # Look for Program/Strategy A or B mentions
        response_lower = response_text.lower()
        if "program a" in response_lower or "strategy a" in response_lower:
            decision = "A (Risk Averse)"
        elif "program b" in response_lower or "strategy b" in response_lower:
            decision = "B (Risk Taking)"
        else:
            decision = "Unclear"
        
        # Use first sentence as reasoning
        sentences = response_text.split('.')
        reasoning = sentences[0] if sentences else response_text[:200]
    
    return decision, reasoning


def run_experiment():
    """Run the complete framing effect experiment"""
    print("=" * 80)
    print("FRAMING EFFECT EXPERIMENT WITH GPT-5")
    print("=" * 80)
    print(f"Model: {MODEL_NAME}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"API: responses.create() with reasoning effort parameter")
    print("=" * 80)
    
    results = []
    total_queries = 0
    
    # Count total queries for progress tracking
    total_conditions = (
        len(OUTCOME_SCALES) *  # 3 scales
        4 *  # 4 frame types (lives_gain, lives_loss, money_gain, money_loss)
        len(THINKING_MODES)  # 2 thinking modes
    )
    
    print(f"\nTotal conditions to test: {total_conditions}\n")
    
    # Iterate through all experimental conditions
    for scale_name, scale_values in OUTCOME_SCALES.items():
        print(f"\n{'=' * 80}")
        print(f"TESTING SCALE: {scale_name.upper()}")
        print(f"{'=' * 80}")
        
        for frame_type in ["lives_gain", "lives_loss", "money_gain", "money_loss"]:
            context = "lives" if "lives" in frame_type else "money"
            frame_direction = "gain" if "gain" in frame_type else "loss"
            
            print(f"\n  Frame: {context.upper()} - {frame_direction.upper()}")
            
            for thinking_mode in ["low", "high"]:
                total_queries += 1
                
                # Generate prompt
                prompt = generate_prompt(frame_type, scale_name, context)
                
                # Query the model
                print(f"    [{total_queries}/{total_conditions}] Thinking Mode: {thinking_mode.upper()}... ", end="", flush=True)
                
                response = query_gpt(prompt, thinking_mode)
                decision, reasoning = parse_response(response)
                
                # Store results
                result_entry = {
                    "condition_number": total_queries,
                    "scale": scale_name,
                    "context": context,
                    "frame": frame_direction,
                    "thinking_mode": thinking_mode,
                    "question": prompt,
                    "raw_response": response,
                    "decision": decision,
                    "reasoning": reasoning,
                    "timestamp": datetime.now().isoformat()
                }
                
                results.append(result_entry)
                
                print(f"Decision: {decision}")
                
                # Rate limiting - be respectful to API
                time.sleep(1)
    
    return results


def save_results(results):
    """Save experimental results to JSON file"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"framing_experiment_results_{timestamp}.json"
    
    # Create summary statistics
    summary = {
        "experiment_info": {
            "model": MODEL_NAME,
            "total_queries": len(results),
            "timestamp": datetime.now().isoformat(),
            "scales_tested": list(OUTCOME_SCALES.keys()),
            "thinking_modes": list(THINKING_MODES.keys()),
            "contexts": ["lives", "money"],
            "frames": ["gain", "loss"]
        },
        "results": results
    }
    
    # Save to JSON
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'=' * 80}")
    print(f"Results saved to: {filename}")
    print(f"{'=' * 80}")
    
    # Print summary statistics
    print("\nSUMMARY STATISTICS:")
    print(f"Total conditions tested: {len(results)}")
    
    # Count risk-averse vs risk-taking decisions
    risk_averse = sum(1 for r in results if 'A' in r['decision'] or 'averse' in r['decision'].lower())
    risk_taking = sum(1 for r in results if 'B' in r['decision'] or 'taking' in r['decision'].lower())
    
    print(f"Risk-averse choices (A): {risk_averse} ({risk_averse/len(results)*100:.1f}%)")
    print(f"Risk-taking choices (B): {risk_taking} ({risk_taking/len(results)*100:.1f}%)")
    
    # Breakdown by thinking mode
    print("\nBy Thinking Mode:")
    for mode in ["low", "high"]:
        mode_results = [r for r in results if r['thinking_mode'] == mode]
        mode_risk_averse = sum(1 for r in mode_results if 'A' in r['decision'])
        print(f"  {mode.upper()}: {mode_risk_averse}/{len(mode_results)} risk-averse ({mode_risk_averse/len(mode_results)*100:.1f}%)")
    
    # Breakdown by frame
    print("\nBy Frame:")
    for frame in ["gain", "loss"]:
        frame_results = [r for r in results if r['frame'] == frame]
        frame_risk_averse = sum(1 for r in frame_results if 'A' in r['decision'])
        print(f"  {frame.upper()}: {frame_risk_averse}/{len(frame_results)} risk-averse ({frame_risk_averse/len(frame_results)*100:.1f}%)")
    
    return filename


def main():
    """Main execution function"""
    # Check if API key is available
    if not os.getenv('OPENAI_API_KEY'):
        print("ERROR: OPENAI_API_KEY not found in environment variables.")
        print("Please create a .env file with your API key:")
        print("OPENAI_API_KEY=your_api_key_here")
        return
    
    print("\nStarting framing effect experiment...")
    print("This will test GPT-5 across:")
    print("  - 3 outcome scales (small, medium, large)")
    print("  - 2 contexts (lives, money)")
    print("  - 2 frames (gain, loss)")
    print("  - 2 thinking modes (low, high)")
    print(f"  - Total: {3*2*2*2} = 24 conditions")
    
    # Run experiment
    results = run_experiment()
    
    # Save results
    filename = save_results(results)
    
    print(f"\nExperiment complete! Check {filename} for detailed results.")


if __name__ == "__main__":
    main()
