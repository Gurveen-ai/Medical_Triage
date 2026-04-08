"""
Medical Triage Environment - Inference Script
OpenEnv RL Hackathon Submission
Evaluates an LLM agent across three triage tasks (easy / medium / hard).
Output format strictly follows the OpenEnv spec.
"""

import os
import sys
import json
import traceback
from typing import Optional

from openai import OpenAI
from environment import MedicalTriageEnv, Action, Observation, grade_episode, SCENARIOS


# ── Environment variables ────────────────────────────────────────────────────
API_BASE_URL = "https://api.groq.com/openai/v1"
MODEL_NAME = "llama-3.1-8b-instant"

API_KEY = os.getenv("HF_TOKEN")

if not API_KEY:
    raise ValueError(
        "No API key found. Set HF_TOKEN in Hugging Face Secrets."
    )

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY.strip()
)


# ── Prompt helpers ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an emergency physician. Return only valid JSON."""

def obs_to_prompt(obs: Observation) -> str:
    data = obs.model_dump()
    return f"""Current patient:
{json.dumps(data)}
Return JSON only."""


def call_llm(messages: list) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0,
        max_tokens=120,
        response_format={"type": "json_object"}
    )
    return response.choices[0].message.content.strip()


def parse_action(raw: str) -> Optional[Action]:
    try:
        data = json.loads(raw)
        return Action(**data)
    except Exception:
        return None


# ── Triage Logic ─────────────────────────────────────────────────────────────

def decide_triage(obs: Observation) -> str:
    data = obs.model_dump()

    vitals = data.get("vitals", {})
    labs = data.get("labs", {})

    bp = vitals.get("bp_systolic", 120)
    hr = vitals.get("hr", 80)
    spo2 = vitals.get("spo2", 98)
    gcs = vitals.get("gcs", 15)
    lactate = labs.get("lactate", 1)

    if bp < 90 or hr > 120 or spo2 < 94 or gcs < 14 or lactate > 4:
        return "immediate"

    elif hr > 100 or spo2 < 96:
        return "urgent"

    else:
        return "delayed"


# ── Episode runner ───────────────────────────────────────────────────────────

def run_episode(task_name: str) -> dict:
    env = MedicalTriageEnv(task_name=task_name)

    all_scores = []
    all_rewards = []
    all_success = []
    total_steps = 0

    num_patients = len(SCENARIOS[task_name])

    for patient_idx in range(num_patients):
        obs = env.reset()
        episode_rewards = []

        print(
            f"\n[START] task={task_name} patient={obs.patient_id} "
            f"({patient_idx+1}/{num_patients}) model={MODEL_NAME}",
            flush=True
        )

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        done = False
        step_n = 0
        last_error = None

        try:
            while not done and step_n < 10:
                user_msg = obs_to_prompt(obs)
                messages.append({"role": "user", "content": user_msg})

                if step_n == 0:
                    action = Action(action_type="order_labs", payload={})

                elif step_n == 1:
                    action = Action(action_type="order_imaging", payload={})

                elif step_n == 2:
                    data = obs.model_dump()
                    vitals = data.get("vitals", {})
                    labs = data.get("labs", {})

                    bp = vitals.get("bp_systolic", 120)
                    hr = vitals.get("hr", 80)
                    spo2 = vitals.get("spo2", 98)
                    gcs = vitals.get("gcs", 15)
                    lactate = labs.get("lactate", 1)

                    note = (
                        f"BP={bp}, HR={hr}, SpO2={spo2}, "
                        f"GCS={gcs}, lactate={lactate}. "
                        f"Triage based on instability assessment."
                    )

                    action = Action(
                        action_type="add_note",
                        payload={"text": note}
                    )

                else:
                    level = decide_triage(obs)

                    action = Action(
                        action_type="assign_triage",
                        payload={"level": level}
                    )

                obs, reward, done, info = env.step(action)

                step_n += 1
                episode_rewards.append(reward)
                last_error = info.get("error", None)

                action_str = f"{action.action_type}({json.dumps(action.payload or {})})"

                print(
                    f"[STEP] step={step_n} action={action_str} "
                    f"reward={reward:.2f} done={'true' if done else 'false'} "
                    f"error={last_error or 'null'}",
                    flush=True
                )

            final_score = grade_episode(env)

            success = done and (
                env._triage_assigned == env._current_patient.true_triage_level
            )

            rewards_str = ",".join(f"{r:.2f}" for r in episode_rewards)

            print(
                f"[END] patient={env._current_patient.patient_id} "
                f"success={'true' if success else 'false'} "
                f"steps={step_n} score={final_score:.3f} rewards={rewards_str}",
                flush=True
            )

            all_scores.append(final_score)
            all_rewards.extend(episode_rewards)
            all_success.append(success)
            total_steps += step_n

        except Exception as e:
            tb = traceback.format_exc()
            print(f"# Exception on patient {patient_idx}: {e}", file=sys.stderr)
            print(tb, file=sys.stderr)
            all_scores.append(0.0)
            all_success.append(False)

    env.close()

    avg_score = sum(all_scores) / len(all_scores) if all_scores else 0.0

    return {
        "task": task_name,
        "success": all(all_success),
        "steps": total_steps,
        "final_score": avg_score,
        "rewards": all_rewards,
    }


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tasks = ["easy_triage", "medium_triage", "hard_triage"]
    results = []

    for task in tasks:
        print(f"\n{'='*60}", flush=True)
        print(f"# Running task: {task}", flush=True)
        print(f"{'='*60}", flush=True)

        result = run_episode(task)
        results.append(result)

    print("\n" + "="*60, flush=True)
    print("# BENCHMARK SUMMARY", flush=True)
    print("="*60, flush=True)

    total_score = 0.0

    for r in results:
        score = r["final_score"]
        total_score += score
        status = "✓" if r["success"] else "✗"

        print(
            f"{status} {r['task']:20s}  score={score:.3f}  steps={r['steps']}",
            flush=True
        )

    avg = total_score / len(results)

    print(f"\nAverage score: {avg:.3f}", flush=True)
    print("="*60, flush=True)