"""
LLM-as-a-Judge Evaluation
===========================
Uses the Anthropic API (Claude) to evaluate generated responses.
Requires ANTHROPIC_API_KEY environment variable.
"""
import os, sys, json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


JUDGE_PROMPT = """You are evaluating the quality of an AI-generated response.
Rate the response on three criteria (1-5 scale each):
1. Fluency: Is the text grammatically correct and natural?
2. Coherence: Does the response logically follow from the instruction?
3. Task Completion: Does the response actually fulfill the instruction?

Instruction: {instruction}
Input: {input}
Expected Output: {expected}
Model Response: {response}

Reply with ONLY a JSON object:
{{"fluency": X, "coherence": X, "task_completion": X, "notes": "brief comment"}}
"""


def evaluate_with_llm(responses_path, output_path=None, max_samples=20):
    """
    Evaluate responses using an LLM judge.
    Falls back to manual scoring template if no API key is available.
    """
    with open(responses_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if not api_key:
        print("ANTHROPIC_API_KEY not set.")
        print("Generating manual evaluation template instead.\n")
        return _generate_manual_template(data[:max_samples], output_path)

    try:
        import requests
    except ImportError:
        print("requests not installed. Generating manual template.")
        return _generate_manual_template(data[:max_samples], output_path)

    results = []
    for i, entry in enumerate(data[:max_samples]):
        prompt = JUDGE_PROMPT.format(
            instruction=entry.get("instruction", ""),
            input=entry.get("input", ""),
            expected=entry.get("output", ""),
            response=entry.get("model_response", ""),
        )
        try:
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "content-type": "application/json",
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": "claude-sonnet-4-20250514",
                    "max_tokens": 200,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=30,
            )
            resp_json = resp.json()
            if "error" in resp_json:
                raise RuntimeError(f"API error: {resp_json['error'].get('message', resp_json['error'])}")
            text = resp_json["content"][0]["text"]
            scores = json.loads(text)
            results.append({**entry, **scores})
            print(f"  [{i+1}/{min(len(data), max_samples)}] "
                  f"F={scores['fluency']} C={scores['coherence']} "
                  f"T={scores['task_completion']}")
        except Exception as e:
            print(f"  [{i+1}] Error: {e}")
            results.append({**entry, "error": str(e)})

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to {output_path}")

    # Summary
    scored = [r for r in results if "fluency" in r]
    if scored:
        avg_f = sum(r["fluency"] for r in scored) / len(scored)
        avg_c = sum(r["coherence"] for r in scored) / len(scored)
        avg_t = sum(r["task_completion"] for r in scored) / len(scored)
        print(f"\n=== LLM Judge Summary ({len(scored)} samples) ===")
        print(f"  Avg Fluency:         {avg_f:.2f}/5")
        print(f"  Avg Coherence:       {avg_c:.2f}/5")
        print(f"  Avg Task Completion: {avg_t:.2f}/5")

    return results


def _generate_manual_template(data, output_path):
    """Generate a template for manual human evaluation."""
    template = []
    for i, entry in enumerate(data):
        template.append({
            "sample_id": i,
            "instruction": entry.get("instruction", ""),
            "input": entry.get("input", ""),
            "expected": entry.get("output", ""),
            "model_response": entry.get("model_response", ""),
            "fluency": "___/5",
            "coherence": "___/5",
            "task_completion": "___/5",
            "notes": "",
        })

    path = output_path or "results/sample_generations/human_eval_template.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(template, f, ensure_ascii=False, indent=2)
    print(f"Manual evaluation template saved to {path}")
    print(f"Fill in the fluency/coherence/task_completion scores (1-5).")
    return template


if __name__ == "__main__":
    evaluate_with_llm(
        "results/sample_generations/sft_test_responses.json",
        "results/sample_generations/llm_judge_results.json",
    )
